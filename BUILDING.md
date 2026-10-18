# Building the Main/Appendices edition

Each papers/<ID>/BUILDING.md gives its pdfLaTeX pass order. Keep its full directory intact. Main and Appendices share auxiliary references; compile both until references stabilize. Collection directories use XeLaTeX for the cover/navigation and pdfLaTeX for PDF-page assembly. Their assembly.json lists exact member PDFs and page starts. Scientific scripts are not needed to read or compile the manuscript; reproduction requirements are entry-point specific. Use a working copy to avoid overwriting retained outputs.
