# Data access and model refitting

For reviewing the reported results, start with the [public workflow](../README.md). To repeat the modelling, obtain the necessary permissions from each cohort and prepare the same harmonised inputs locally. The cohort archives supply survey files. The derived panels and harmonised fields are specific to this study.

| Cohort | Data provider | Analyses |
| --- | --- | --- |
| HRS | [Health and Retirement Study](https://hrs.isr.umich.edu/) | FI, reproductive history and mortality |
| ELSA | [English Longitudinal Study of Ageing](https://www.elsa-project.ac.uk/) | FI and reproductive history |
| CHARLS | [China Health and Retirement Longitudinal Study](https://charls.pku.edu.cn/) | FI, reproductive history and mortality |
| SHARE | [Survey of Health, Ageing and Retirement in Europe](https://share-eric.eu/) | FI |
| KLoSA | [Korean Longitudinal Study of Aging](https://survey.keis.or.kr/eng/klosa/klosa01.jsp) | FI |
| MHAS | [Mexican Health and Aging Study](https://www.mhasweb.org/) | FI |

Follow each provider’s registration and use conditions. Keep source and derived participant records outside the repository. [input_columns.json](input_columns.json) lists the 22 files and required columns.

| Base path | Relative location | Data structure |
| --- | --- | --- |
| `MENOPAUSE_ROOT` | `derived/` | Two longitudinal FI panels, three menopause report tables and three cross-wave history tables |
| `MENOPAUSE_ROOT` | `submission/release_v9/results/` | Two baseline or demographic files, three mixture files and six clustering files |
| `SMOKING_RAW_ROOT` | `hrs.csv`, `elsa.csv`, `charls.csv` | Three cleaned interview panels. The `waves/` prefix in the JSON identifies this second root. Place the files directly inside it. |

Use UTF-8 comma-separated text with gzip compression for `.csv.gz`. Preserve source identifiers, wave numbering and missing values. Interview panel fields may carry a label after ` (`. The input check reads headers only. It cannot establish cohort eligibility or verify the meaning of each field.

## Input definitions

- The panel key is `cohort`, `pid`, `wave_std`. Age is in years. Each `*_def` item is a deficit indicator. `n_def` counts assessed items. A valid FI ranges from zero to one and requires at least ten items. The v4 file determines baseline. The v5 file includes CHARLS wave 6 for follow-up.
- In the interview panels, the study coding for women is `ragender = 0`. Disease and smoking indicators use 0 for no, 1 for yes and missing for unknown. Preserve cohort-specific education, wealth and age fields. `cohort_reader.py` maps wave years and cleans identifiers. `baseline_smoking.py` takes smoking from the first FI wave.
- Menopause files contain age in years and a report wave. The primary analyses take the first usable source value before applying the age criteria. Reconciled histories are used in separate comparisons. See `inputs.py` and `report_timing.py` for the mappings.
- The socioeconomic table provides education category (`edu` 1–3), partnership and economic tertile. The mixture and cluster files supply fixed assignments, fitted curves, stability statistics and profiles. `profile_summaries.py` derives the aggregate inputs for Figures S1–S3. Observed mixture means require at least 40 visits per cell.

## Installation and execution

Use the environment created in the README. Install the analysis dependencies with `python -m pip install -r requirements-analysis.txt` using that environment’s Python interpreter. The R step uses `survival` and `cmprsk`. To install them in a new R library, run `install.packages(c("survival", "cmprsk"))` in R. See the [validation record](VALIDATION.md) for the tested versions. Add `Rscript` to the executable search path or set `RSCRIPT` to its full path.

The examples below use illustrative local paths.

**PowerShell**

```powershell
$env:MENOPAUSE_ROOT = 'D:/study'
$env:SMOKING_RAW_ROOT = 'D:/study/waves'
.venv\Scripts\python.exe run.py check-inputs
.venv\Scripts\python.exe run.py refit
```

**Bash**

```bash
export MENOPAUSE_ROOT=/path/to/study
export SMOKING_RAW_ROOT=/path/to/study/waves
.venv/bin/python run.py check-inputs
.venv/bin/python run.py refit
```

Use a working environment suitable for the cohort data. The competing-risk step creates a temporary interview file for R and removes it on exit. `outputs/refit/estimates/` contains rerun summaries. `outputs/refit/comparison.csv` identifies differences from the archive. Rerunning a step replaces its own derived outputs. Allow tens of minutes or longer for modelling, depending on storage speed and processor.

Use `python run.py refit --start-at patterns` to resume at the disease-pattern stage if all earlier steps completed with the same inputs. `python run.py report` validates and renders existing refit estimates. Keep Python optimisation disabled so that sample size and consistency checks run.
