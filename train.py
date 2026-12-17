import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset

from common import CLASSES, image_paths, load_image, load_mask

NEEDLE = CLASSES.index("Needle")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--loss", choices=["ce", "combo", "combo_present"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--crops-per-epoch", type=int, default=1440)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--needle-fraction", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--head", choices=["single", "multi"], default="single")
    parser.add_argument("--encoder-weights", default="imagenet")
    return parser.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_split(split):
    paths = image_paths(split)
    return [load_image(p) for p in paths], [load_mask(p) for p in paths]


def to_tensor(image):
    return (torch.from_numpy(image).permute(2, 0, 1).float() / 255 - MEAN) / STD


class CropDataset(Dataset):
    def __init__(self, images, masks, crops_per_epoch, crop_size, needle_fraction, seed):
        self.images = images
        self.masks = masks
        self.needle_pixels = [np.argwhere(mask == NEEDLE) for mask in masks]
        self.crops_per_epoch = crops_per_epoch
        self.crop_size = crop_size
        self.needle_fraction = needle_fraction
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return self.crops_per_epoch

    def __getitem__(self, _):
        index = self.rng.integers(len(self.images))
        image, mask, needle = self.images[index], self.masks[index], self.needle_pixels[index]
        height, width = mask.shape
        size = self.crop_size

        if len(needle) > 0 and self.rng.random() < self.needle_fraction:
            y, x = needle[self.rng.integers(len(needle))]
            top = np.clip(y - self.rng.integers(size), 0, height - size)
            left = np.clip(x - self.rng.integers(size), 0, width - size)
        else:
            top = self.rng.integers(height - size + 1)
            left = self.rng.integers(width - size + 1)

        image = image[top:top + size, left:left + size]
        mask = mask[top:top + size, left:left + size]

        if self.rng.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if self.rng.random() < 0.5:
            image, mask = image[::-1], mask[::-1]
        gamma = self.rng.uniform(0.5, 1.5)
        image = (255 * (image / 255) ** gamma).astype(np.uint8)

        return to_tensor(np.ascontiguousarray(image)), torch.from_numpy(np.ascontiguousarray(mask)).long()


def focal_tversky_loss(logits, target, present_only=False, alpha=0.7, beta=0.3, exponent=0.75, smooth=1.0):
    probs = logits.softmax(dim=1)
    one_hot = F.one_hot(target, len(CLASSES)).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    true_pos = (probs * one_hot).sum(dims)
    false_neg = ((1 - probs) * one_hot).sum(dims)
    false_pos = (probs * (1 - one_hot)).sum(dims)
    tversky = (true_pos + smooth) / (true_pos + alpha * false_neg + beta * false_pos + smooth)
    loss = (1 - tversky) ** exponent
    if present_only:
        loss = loss[one_hot.sum(dims) > 0]
    return loss.mean()


class MultiKernelHead(nn.Module):
    def __init__(self, in_channels, classes):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv2d(in_channels, classes, k, padding=k // 2) for k in (1, 3, 5))

    def forward(self, x):
        return torch.stack([conv(x) for conv in self.convs], dim=1)


def build_model(head="single", encoder_weights=None):
    model = smp.Unet("mobilenet_v2", encoder_weights=encoder_weights, classes=len(CLASSES))
    if head == "multi":
        model.segmentation_head = MultiKernelHead(model.segmentation_head[0].in_channels, len(CLASSES))
    return model


def predict_classes(model, images):
    output = model(images)
    if output.dim() == 5:
        return output.softmax(dim=2).mean(dim=1).argmax(dim=1)
    return output.argmax(dim=1)


def model_loss(output, target, kind):
    if output.dim() == 5:
        return sum(compute_loss(output[:, h], target, kind) for h in range(output.shape[1])) / output.shape[1]
    return compute_loss(output, target, kind)


def compute_loss(logits, target, kind):
    ce = F.cross_entropy(logits, target)
    if kind == "ce":
        return ce
    return 0.5 * (ce + focal_tversky_loss(logits, target, present_only=kind == "combo_present"))


@torch.no_grad()
def evaluate(model, images, masks, device):
    model.eval()
    confusion = torch.zeros(len(CLASSES), len(CLASSES), dtype=torch.long)
    for image, mask in zip(images, masks):
        prediction = predict_classes(model, to_tensor(image).unsqueeze(0).to(device)).cpu().flatten()
        target = torch.from_numpy(mask).long().flatten()
        confusion += torch.bincount(target * len(CLASSES) + prediction, minlength=len(CLASSES) ** 2).view(
            len(CLASSES), len(CLASSES)
        )
    true_pos = confusion.diag().float()
    union = confusion.sum(0).float() + confusion.sum(1).float() - true_pos
    iou = (true_pos / union.clamp(min=1)).tolist()
    return iou, float(np.mean(iou[1:]))


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()
    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    print(f"Using {device}, writing to {run_dir}")

    start = time.time()
    train_images, train_masks = load_split("Train")
    val_images, val_masks = load_split("Validation")
    print(f"Loaded data in {time.time() - start:.0f} s")

    dataset = CropDataset(
        train_images, train_masks, args.crops_per_epoch, args.crop_size, args.needle_fraction, args.seed
    )
    loader = DataLoader(dataset, batch_size=args.batch_size)

    weights = None if args.encoder_weights == "none" else args.encoder_weights
    model = build_model(args.head, weights).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.1, patience=8)

    columns = ["epoch", "train_loss", "val_miou"] + [f"val_iou_{c}" for c in CLASSES] + ["lr", "train_s", "val_s"]
    with open(run_dir / "history.csv", "w", newline="") as f:
        csv.writer(f).writerow(columns)

    best_miou, best_epoch = -1.0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        start = time.time()
        total = 0.0
        for images, targets in loader:
            images, targets = images.to(device), targets.to(device)
            loss = model_loss(model(images), targets, args.loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
        train_loss = total / len(dataset)
        train_s = time.time() - start

        start = time.time()
        val_iou, val_miou = evaluate(model, val_images, val_masks, device)
        val_s = time.time() - start
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_miou)

        with open(run_dir / "history.csv", "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, val_miou, *val_iou, lr, train_s, val_s])
        print(
            f"Epoch {epoch:3d} | loss {train_loss:.4f} | val mIoU {val_miou:.4f} | "
            f"needle {val_iou[NEEDLE]:.4f} | train {train_s:.0f} s | val {val_s:.0f} s"
        )

        if val_miou > best_miou:
            best_miou, best_epoch = val_miou, epoch
            torch.save(model.state_dict(), run_dir / "model.pt")
        elif epoch - best_epoch >= args.patience:
            print(f"No improvement for {args.patience} epochs, stopping")
            break

    del train_images, train_masks, val_images, val_masks
    model.load_state_dict(torch.load(run_dir / "model.pt", map_location=device))
    test_images, test_masks = load_split("Test")
    test_iou, test_miou = evaluate(model, test_images, test_masks, device)
    result = {"best_epoch": best_epoch, "val_miou": best_miou, "test_miou": test_miou}
    result.update({f"test_iou_{c}": v for c, v in zip(CLASSES, test_iou)})
    (run_dir / "test.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
