# Deep Learning Exam: Surgical Tool and Needle Segmentation

Semantic segmentation of the SDU Robotics laboratory dataset (surgical tool shafts, end-effectors, suture needles, suture pad and needle insertion points), building on Andersen et al. (2021), "Real-Time Segmentation of Surgical Tools and Needle Using a Mobile-U-Net".

## Data

The dataset is not stored in this folder. Download `DATA.zip` from https://zenodo.org/records/4891896 and unpack it so the folders look like this:

```
~/data/surgical-seg/
    Images/Train, Images/Validation, Images/Test
    Labels/Train, Labels/Validation, Labels/Test, Labels/Color_code.txt
```

The masks are colour-coded PNGs. `common.py` turns them into class numbers.

## Set up the environment

Create a virtual environment with Python 3.13 and install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

To use the notebooks in VS Code, open this folder, open a notebook and select the `.venv` kernel. If it is not listed, choose Select Another Kernel > Python Environments and reload the window.

## Notebooks

- `01_data.ipynb`: counts images per split, class frequencies and example images. Writes `class_table.tex` and `data_examples.png` to `report/doc/material/src`.
- `03_results.ipynb`: run after all training runs have finished (a few minutes). Compares the three loss functions over the seeds and with the paper. Writes `results_table.tex`, `training_cost_table.tex`, `iou_per_class.png`, `learning_curves.png`, `confusion_matrices.png`, `needle_size_vs_iou.png`, `predictions.png` and `class_presence.png`.

## Train

Training runs from the terminal, not a notebook, so a run survives VS Code closing. Each run writes to `runs/<name>/`: `config.json`, `history.csv` (one row per epoch), `model.pt` (the best epoch on validation mean IoU) and `test.json` (test IoU per class for that model).

Smoke test (2 epochs, to measure the time per epoch):

```bash
source .venv/bin/activate
python train.py --loss ce --name smoke --epochs 2
```

Loss functions (`--loss`):

- `ce`: cross-entropy.
- `combo`: the mean of cross-entropy and Focal Tversky, with Focal Tversky averaged over all classes.
- `combo_present`: the same, but Focal Tversky is averaged only over the classes present in the batch.

The final runs are in `runs/`: `combo` with up to 100 epochs (it had converged), `ce` and `combo_present` with up to 200 epochs. `runs_e100/` keeps the first `ce` and `combo` runs, which both stopped at 100 epochs, for comparing how fast each loss learns. `caffeinate -i` keeps the Mac awake while the runs train:

```bash
for seed in 0 1 2; do
  caffeinate -i python train.py --loss combo_present --seed $seed --epochs 200 --name combo_present_seed$seed
done
for seed in 0 1 2; do
  caffeinate -i python train.py --loss ce --seed $seed --epochs 200 --name ce_seed$seed
done
```

Needle-gap investigation: two extra configurations with the present-classes loss, three seeds each. `--needle-fraction 0.9` centres 90% of the crops on a needle, and `--head multi` uses the multi-kernel output layer of Andersen et al. (1×1, 3×3 and 5×5 kernels, loss averaged over the three outputs, softmax probabilities averaged for prediction). Section 12 of `03_results.ipynb` compares them.

```bash
for seed in 0 1 2; do
  caffeinate -i python train.py --loss combo_present --needle-fraction 0.9 --seed $seed --epochs 200 --name combo_present_needle09_seed$seed
done
for seed in 0 1 2; do
  caffeinate -i python train.py --loss combo_present --head multi --seed $seed --epochs 200 --name combo_present_multi_seed$seed
done
```

The first run downloads the ImageNet weights for the MobileNetV2 encoder.

## Build the report

Run the notebooks first, since the report includes the figures and tables they generate. Then start Docker and run:

```bash
cd report
docker build -t exam-report .
docker run --rm -v "$(pwd):/workdir" exam-report make report.pdf
```

The PDF is written to `report/doc/report.pdf`. The `docker build` step is only needed the first time.

The report is two-column. For one column, change `twocolumn` to `onecolumn` in the first line of `report/doc/report.tex`. Wide figures use `figure*`, which works in both layouts.
