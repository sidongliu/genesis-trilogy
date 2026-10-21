# Building HAFF-D

Keep Main and Appendices PDFs in the same directory for their bidirectional links. Extract the Sources_and_Supplements ZIP next to the downloaded PDFs.

The source files require pdfLaTeX (TeX Live with the packages named in the source). Compile from this directory; auxiliary files must remain here between passes.

```sh
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error HAFF_D_Main.tex
```

Scientific scripts and their retained outputs are included where applicable. Python requirements depend on the entry point (commonly numpy, scipy, sympy, mpmath). Historical checks preserve their original parameter scope; their presence does not mean every long simulation was rerun for this edition. Run scripts in a working copy. No editorial generator, build cache or internal review report is required.

Two directly runnable scientific entries, from this directory, are:

```sh
python3 scripts/research_thermal_protection_bridge_codex_20261009/checks.py
python3 scripts/revision_execution_20261011_worker_parallel_gravity_HAFF-D_v1/checks.py
```

They need NumPy and SciPy and write results beside each script. The thermal entry reads the supplied sibling file `scripts/research_learned_quantum_access_codex_20261009/checks.json`. It includes the original finite 20,000-history pilots. The response entry checks the finite symbolic identities, retained-state estimates and ODE comparison; its historical manuscript-to-manuscript proof comparison remains in the research archive. The scientific calculations are unchanged. `python3 scripts/rerun_short.py` is a separate shorter selection of headline checks.


## Formation edition

The complete formation addendum, where present, is included at the end of Appendices; its B/G/D/C displayed numbers are preserved. No separate addendum PDF is required. Other-paper PDF pointers use the public repository; within-paper pointers use the paired local PDF. Keep both PDFs and the extracted source files together.
