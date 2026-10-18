# Consciousness Trilogy

Read the Main and Appendices PDFs together in the same directory. Their cross-volume links resolve without any source files.

For sources, extract the Sources_and_Supplements ZIP into an empty folder. The archive contains `collections/Consciousness_Trilogy_Complete_Collection/` and the required `papers/` members. Place the two downloaded collection PDFs in `collections/Consciousness_Trilogy_Complete_Collection/`.

The collection TeX files assemble the included front matter and canonical member PDFs with pdfLaTeX; member TeX sources and scientific supplements are also included. Front matter uses XeLaTeX. Run from this directory, for example:

```sh
xelatex frontmatter_Main.tex
xelatex frontmatter_Appendices.tex
pdflatex Consciousness_Trilogy_Complete_Collection_Main.tex
pdflatex Consciousness_Trilogy_Complete_Collection_Appendices.tex
```

The TeX assembly reproduces page content, not the rebound PDF cross-volume annotations or bookmarks. The supplied PDFs carry those navigation enhancements. `assembly.json` lists member hashes and actual page starts. Each member directory explains how to rebuild that paper.
