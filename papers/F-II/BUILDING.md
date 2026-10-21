# Building F-II

Keep Main and Appendices PDFs in the same directory for their bidirectional links. Extract the Sources_and_Supplements ZIP next to the downloaded PDFs.

The source files require pdfLaTeX (TeX Live with the packages named in the source). Compile from this directory; auxiliary files must remain here between passes.

```sh
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Foundation_II_Main.tex
```

Scientific scripts and their retained outputs are included where applicable. Python requirements depend on the entry point (commonly numpy, scipy, sympy, mpmath). Historical checks preserve their original parameter scope; their presence does not mean every long simulation was rerun for this edition. Run scripts in a working copy. No editorial generator, build cache or internal review report is required.

For the section numbers, use `supplemental/reproducibility/run_check.py calculate_f2_numbers.py --output-dir /path/to/a/new/run`. This numeric-only script replaces the old manuscript-writing generator.


## Formation edition

The complete formation addendum, where present, is included at the end of Appendices; its B/G/D/C displayed numbers are preserved. No separate addendum PDF is required. Other-paper PDF pointers use the public repository; within-paper pointers use the paired local PDF. Keep both PDFs and the extracted source files together.
