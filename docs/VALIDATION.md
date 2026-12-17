# Reproduction record for version 1.0.0

The reference is the English manuscript, revision 18. All 21 reference tables were checked against the Word tables after normalising layout whitespace. The 12 original PNGs matched the embedded images. No manuscript file is needed to run these checks on the released displays.

## Environment

Tests used 64-bit Windows, Python 3.14.6 and R 4.6.1 with `survival` 3.8-6 and `cmprsk` 2.2-12. `requirements.txt` and `requirements-analysis.txt` give the direct Python package versions. A CPU is sufficient. Installing the display dependencies in a new environment normally takes a few minutes with binary wheels. Network and disk speed affect installation and runtime. Other operating systems have not been tested.

## Public figures and tables

The aggregate workflow reproduced all 2,217 header and data cells. `checks/tables.json` contains SHA-256 digests of the ordered cell strings. `run.py` compares these strings after reading each newly written CSV and checks the 12 PNG, SVG and PDF files in each format. The PNGs generated from the archived estimates matched the original RGB pixels on the test system. Font availability and rendering libraries can change text spacing or pixel values on other systems.

## Refitting with the study panels

The 22 input headers were checked. The analysis steps ran on the harmonised study inputs, including the five-fold discrimination models, 1,000 participant resamples for each survival analysis and the R competing-risk models. Results from these steps regenerated all 2,217 table cells, including the fixed entries described in the [analysis map](ANALYSES.md). These checks do not independently reconstruct the upstream harmonisation or the reference-only estimates.

The comparison used 52 aggregate CSV files. Of these, 51 matched within the numeric tolerances in `checks/compare.py` (relative 10⁻⁷, absolute 10⁻⁹). In Figure S2A, the KLoSA candidate with four clusters had a mean silhouette of 0.513414 on refitting and 0.513616 in the archive. Both runs selected two clusters. The comparison report records this difference separately and checks all other cells. The public workflow plots the archived value. The refit workflow plots the new value. Table S3a and the main estimates were unchanged.

The analysis retains the original random seeds. The AUC model fits unpenalised logistic regression with `C=np.inf` for scikit-learn 1.9.1. Its 12 AUC comparisons and the 12 C-index comparisons matched the source results. The sample-size checks for CHARLS use the current risk sets of 10,493 women for cardiovascular disease, 11,823 for stroke and 11,386 for diabetes.
