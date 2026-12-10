# Building the Main/Appendices edition

Each `papers/<ID>/` directory holds the TeX sources, local dependencies and retained scientific
reproduction inputs of one paper; its `BUILDING.md`, where present, describes the earlier pass order.
Main and Appendices share auxiliary references; compile both until references stabilize.

The December 2026 publication PDFs (57 individual PDFs and 14 collection volumes) are produced by the
publication pipeline in [`tools/december2026/`](tools/december2026/BUILD_DECEMBER2026.md): stage an
isolated build root from this repository, compile each pair three passes, apply the HAFF-A alias step,
finalize PDF metadata and historical destination aliases, then assemble the collections with Python
(cross-volume annotations and bookmarks require this step; the `pdfpages` entrance TeX alone does not
reproduce them). Scientific scripts are not needed to read or compile the manuscripts and are not rerun.
Use a working copy to avoid overwriting retained outputs. `tools/assemble_collection.py` is the
October 2026 tool and is retained for history.
