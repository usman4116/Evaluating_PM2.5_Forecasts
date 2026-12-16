# Build the manuscript

Open `main.tex` as the main document. Keep `data_methods.tex`, `results.tex`, `verified_results.tex`, the `figures/` folder, `references.bib`, and the included `IEEEtran.cls` and `IEEEtran.bst` files together.

From this folder, use `latexmk -pdf main.tex` (or pdfLaTeX, BibTeX on `main`, then pdfLaTeX twice). The table values and vector figures are already included; no dashboard, model training, or network access is needed to compile.

The source ZIP builds the article, not the research supplement. The parent research package contains the archived readings, matched predictions, and analysis scripts. To regenerate the tables or figures from the evidence, follow `reports/TECHNICAL_NOTES.md` in that package. Confirm author information and disclosures before uploading to a journal.
