TARGETS = \
	report.pdf

SHARED_DEPS = \
	Makefile \
	shared.tex \

REPORT_DEPS = \
	${SHARED_DEPS} \
	meta.tex \
	references.bib \
	report/*.tex \
	material/src/* \

LATEX_ENGINE = lualatex


all: ${TARGETS}

clean:
	touch ${TARGETS}
	rm    ${TARGETS}

mrproper: clean
	touch d~ d.atfi d.aux d.bbl d.bcf d.blg d.lof d.log d.out d.run.xml d.toc d.upa d.upb
	rm    *~ *.atfi *.aux *.bbl *.bcf *.blg *.lof *.log *.out *.run.xml *.toc *.upa *.upb


.report_timestamp: report.tex ${REPORT_DEPS}
	cd .. ; bin/generate-tex-includes PDF doc/report.tex doc
	touch .report_timestamp


report.pdf: report.tex ${REPORT_DEPS} .report_timestamp
	${LATEX_ENGINE} -shell-escape report.tex
	biber report.bcf
	${LATEX_ENGINE} -shell-escape report.tex
	${LATEX_ENGINE} -shell-escape report.tex
