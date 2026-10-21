# Building C-II

Keep Main and Appendices PDFs in the same directory for their bidirectional links. Extract the Sources_and_Supplements ZIP next to the downloaded PDFs.

The source files require pdfLaTeX (TeX Live with the packages named in the source). Compile from this directory; auxiliary files must remain here between passes.

```sh
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error CII_Higher_Dimensional_Main.tex
```

Scientific scripts and their retained outputs are included where applicable. Python requirements depend on the entry point (commonly numpy, scipy, sympy, mpmath). Historical checks preserve their original parameter scope; their presence does not mean every long simulation was rerun for this edition. Run scripts in a working copy. No editorial generator, build cache or internal review report is required.

For the finite classical source checks, run `python3 scripts/twojet/checks.py` from this directory. It writes `scripts/twojet/CHECK_RESULTS.json`. The broader short entry is `python3 scripts/rerun_short.py`; it also runs the rational and restricted-feedback checks. These entries need NumPy and SciPy. The two-jet polynomial, quadrature and tensor-design calculations are unchanged. Old manuscript-to-manuscript proof and label comparisons are maintained in the research archive, outside this scientific entry.


## Formation edition

The complete formation addendum, where present, is included at the end of Appendices; its B/G/D/C displayed numbers are preserved. No separate addendum PDF is required. Other-paper PDF pointers use the public repository; within-paper pointers use the paired local PDF. Keep both PDFs and the extracted source files together.
