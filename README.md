# Baseline frailty, age at menopause, and cardiometabolic outcomes among women in six ageing cohorts

**Analysis code · Version 1.2.0 · Yue Ma**

This repository accompanies a study of 136,877 women in HRS, ELSA, CHARLS, SHARE, KLoSA and MHAS. It compares continuous and median-split baseline frailty indices (FI) as well as fixed binary and multi-tier clinical cut-offs, evaluates incremental discrimination beyond traditional cardiovascular risk factors, examines menopause timing, frailty, cardiovascular disease, mortality and restricted mean survival, and tests continuous FI by age at menopause interactions.

## Reproduce all figures and tables

The included aggregate estimates are sufficient for 14 figures and 24 tables. This workflow uses no participant records or R installation. For a quick check with Python alone, run `python run.py public --tables-only`.

To reproduce the complete set of displays, open a terminal in the directory containing `run.py`. Use Python 3.14 in a fresh environment.

**Windows PowerShell**

```powershell
py -3.14 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe run.py public
```

**macOS or Linux**

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py public
```

Allow about a minute after installation. A first run may take longer while Matplotlib builds its font cache.

| Output directory | Expected output |
| --- | --- |
| `outputs/public/figures/` | Figures 1–7 and S1–S7 in PNG at 600 dpi, editable SVG and PDF |
| `outputs/public/tables/` | Three main and twenty-one supplementary CSV tables (Tables 1–3, S1–S19 counting lettered parts separately), and `captions.md` |

A successful run reports that 3,234 cells match the reference and all three formats are readable for each figure. For example, Table 3 shows that women with early menopause and higher FI had 2.04 fewer years of restricted mean survival in HRS and 1.58 fewer years in CHARLS between ages 60 and 85 than women with later menopause and lower FI. See the [figure legends](docs/FIGURE_LEGENDS.md) for the plotted contrasts.

## Refit the models

The [input guide](docs/DATA_ACCESS.md) describes the study panels and software needed for refitting. `python run.py check-inputs` checks the files and software. `python run.py refit` runs the analyses and renders the displays under `outputs/refit/`. Results are compared with the packaged estimates. This route starts with harmonised study panels, fixed trajectory assignments and selected historical summaries. Raw survey harmonisation and original mixture fitting fall outside this release.

The [figure and table map](docs/ANALYSES.md) identifies each model and the descriptive and sensitivity rows retained from the study archive. The [validation record](docs/VALIDATION.md) describes the software versions, checks and numerical variation observed during refitting.

## Citation and licence

Ma, Y. *Analysis code for baseline frailty, age at menopause, and cardiometabolic outcomes among women in six ageing cohorts*. Version 1.2.0. Computer software. See [CITATION.cff](CITATION.cff) for machine-readable metadata.

The code and documentation are available under the [MIT License](LICENSE). The cohort archives govern access to their participant records, which are excluded from this release.
