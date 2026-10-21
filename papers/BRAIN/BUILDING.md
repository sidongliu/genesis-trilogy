# Building BRAIN

Keep Main and Appendices PDFs in the same directory for their bidirectional links. Extract the Sources_and_Supplements ZIP next to the downloaded PDFs.

The source files require pdfLaTeX (TeX Live with the packages named in the source). Compile from this directory; auxiliary files must remain here between passes.

```sh
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Main.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Appendices.tex
pdflatex -interaction=nonstopmode -halt-on-error Brain_Anchor_v2_Main.tex
```

Scientific scripts and their retained outputs are included where applicable. Python requirements depend on the entry point (commonly numpy, scipy, sympy, mpmath). Historical checks preserve their original parameter scope; their presence does not mean every long simulation was rerun for this edition. Run scripts in a working copy. No editorial generator, build cache or internal review report is required.

Run `python3 scripts/subject_maintenance_writeback_codex_20261009/checks.py` from this directory for the exact maintenance certificates and interval witnesses (requires mpmath). It also verifies the hashes of the three scientific P6b files listed in the adjacent `P6b_received.json` and reads their retained re-formation table. The public manifest contains only `m4_reformation.py`, its model dependency `m_merged.py`, and `m4_reformation_output.json`; the original 28-file research receipt also contained notes, old drafts and unrelated checks. Consequently the output reports three supplied files. Table values are unchanged. Checking that retained table does not rerun the sparse solves.

To reproduce the longer re-formation calculation, run `m4_reformation.py` from `scripts/subject_maintenance_writeback_codex_20261009/received_P6b/scripts/` in a working copy, with NumPy and SciPy installed. This is the same scientific model supplied with T-DOME III, not a second independent experiment.


## Formation edition

The complete formation addendum, where present, is included at the end of Appendices; its B/G/D/C displayed numbers are preserved. No separate addendum PDF is required. Other-paper PDF pointers use the public repository; within-paper pointers use the paired local PDF. Keep both PDFs and the extracted source files together.
