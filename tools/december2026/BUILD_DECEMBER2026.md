# Rebuilding the December 2026 Edition PDFs

Requirements: Python 3 with PyMuPDF and pypdf; TeX Live with pdfLaTeX and XeLaTeX and the packages
used by the member sources. Scientific scripts and data in `papers/<ID>/` are retained inputs and
are not rerun by this procedure.

## 1. Stage an isolated build root

The build scripts use the release-candidate layout (`Sources/`, `Historical_Collection_Sources/`,
`Build/`). Stage it from a checkout of this repository into an empty directory:

```sh
python3 -I tools/december2026/stage_build_root.py . /path/to/empty/build_root
cd /path/to/empty/build_root
```

The helper copies only the inputs listed in `sources_manifest.csv` (571 files from `papers/<ID>/`),
`historical_inputs.csv` (42 October collection templates; identical to the same paths at commit
`97391f1827db4b2a986b882cd7e1b4c896060494`), the six scripts and `Title_Concept_DOI_Register.tsv`,
and checks every SHA-256.

## 2. Build

```sh
python Build_Individual_PDFs.py
python Build_HAFF_A_Aliases.py Build/HAFF-A
(cd Build/HAFF-A && pdflatex -interaction=nonstopmode -halt-on-error HAFF_A_Appendices.tex && pdflatex -interaction=nonstopmode -halt-on-error HAFF_A_Appendices.tex)
python Finalize_Individual_PDFs.py
python Build_Collections.py
python Verify_Publication.py
```

`Build_HAFF_A_Aliases.py` reads `CROSS_REFERENCE_ALIASES.json`, staged with the HAFF-A sources.
`Finalize_Individual_PDFs.py` writes `Compatibility_Destination_Aliases.json` (a reference copy of
the expected output is kept in this directory for comparison), the individual PDF audit and the
normalized title register. `Build_Collections.py` reads the register and the historical templates,
then writes the seven collections, their frontmatter and assembly records.

## 3. What reproduces

An independent rebuild on a second machine (TeX Live 2025, pdfTeX 1.40.27) reproduced all 71 PDFs
with identical printed characters, page counts, bookmarks, named destinations, aliases and links.
Byte-level differences come only from the build environment (timestamps, trailer IDs, producer
strings). Checksums in this repository describe the published files, not a bit-for-bit guarantee
on other TeX installations.

`Repair_Reviewed_Destinations.py` (a one-time repair of an earlier candidate) is not part of this
procedure and must not be run on the published PDFs.
