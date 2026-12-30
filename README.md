# Predicting the size of feature-selection leakage

Code, calculator and summary results for:

Lavanya V, Ashok Kumar T A. *Feature-selection leakage in automated depression detection using MRI: a predictive formula for correlated features.* Manuscript in preparation. CMR University, Bengaluru, India.

Choosing features on all participants before cross-validation inflates the AUC. The paper gives a formula for the expected size of this inflation when features are correlated, and tests it on real brain connectivity.

## Start here

| I want to | Go to |
|---|---|
| Estimate the AUC expected from leakage alone | `leakage_calculator/` |
| See the current harmonisation formula in code | `code/revision/r1_formula2_tables.py` (function `full`) |
| Rebuild the harmonisation tables from stored results | the command below |

```
pip install -r requirements.txt
python code/revision/r1_formula2_tables.py results/revision
```

This recalculates the predictions in Table 5, Table S3, Table S6 and Figure 4. It needs no participant data and takes a few seconds.

## Which script gives which result

"Data" means that the script needs participant-level files, which are not included (see below).

| Paper | Script | Data |
|---|---|---|
| Tables 3 and S10 (feature selection, random labels) | `code/analysis_v7/yaleA.py`, `abideA.py`, `spec.py` | yes |
| Table 4, Figure S1 | `code/studyD/d2.py` | yes |
| Figure 3 | `code/studyD/d5.py` | yes |
| Observed values in Table 5 | `code/analysis_v7/harm2.py`, `harm3.py`; `code/studyD/a2_check.py` | yes |
| **Predictions in Tables 5, S3 and S6, and Figure 4** | **`code/revision/r1_formula2_tables.py`** | no |
| Table 6, Yale | `code/analysis_v7/runB.py`, `kern.py`, `final.py`, `klr2.c` | yes |
| Table 6, three cohorts | `code/analysis_v7/studyC.py` | yes |
| Table 7 | `code/analysis_v7/likeforlike.py`, `studyC.py` (logistic regression); `c_ctrl.py` (sign-weighted score and formula) | yes |
| Table 8, Figure 6 | `code/studyD/d1.py`, `d1_check.py` | yes |
| Table S4, Figure 7 | `code/studyD/d4.py` | yes |
| Tables 9 and S5 | `code/studyE/e1e3.py` | yes |
| Observed values in Table S6 | `code/studyE/e2.py` | yes |
| Tables S1 and S2 | `code/ds002748_traits/` | yes |
| Table S8 | `code/revision/a4_var.py` | yes |
| Tables S9 and S11 | `code/revision/a2_three.py` | yes |
| Note S3 | `code/revision/b2_toy_unequal_variance.py` | last part only |
| Table S12, Note S1 | `code/revision/b1_toy_constant_scale.py`, `a1_sym.py` | no |
| Note S2 (relation to Wray et al., 2013) | `code/revision/a6_wray.py`, `a7_extra.py` | last part only |
| Table S14 (participants) | `code/revision/r4_participants.py` | yes |
| Yale AUC within folds | `code/revision/a5_yale.py` | yes |
| Sex check in the three cohorts (0.68 and 0.70) | `code/revision/r6_sex_check.py` | yes |

## Old files, kept for the record

The harmonisation formula was corrected during the work. These files use **earlier versions** and carry a note in their first line: `harm.py`, `harm2.py`, `harm3.py` and `simth.py` in `code/analysis_v7/`; `harmonisation_corrected.py`, `d3.py` and `a2_check.py` in `code/studyD/`; and `e2.py` in `code/studyE/`. They are needed because they also produced the observed values, which did not change.

- **Predictions** stored in `results/studyA_harmonisation/`, `results/studyD/d3.json`, `results/studyD/a2_check.json` and `results/studyE/e2.json` come from an earlier version. Use `results/revision/formula2_v5.json`.
- `code/studyE/equation_check.py` compares the earlier version (`th`) with the current one (`th2`).
- `code/revision/` prints both versions. The names `pub`, `published` and `v46` mean the earlier one; `full` and `exact` mean the current one.
- `results/studyC/controls_and_A1.json` holds the first sex check (0.69 and 0.72), which counted one person without a recorded sex as male. The corrected values are 0.68 and 0.70.
- `figures/figures_2_4_5.py` draws the earlier Figure 4. The current one comes from `r1_formula2_tables.py`.

## Data

No participant-level data are included. All datasets are open:

- OpenNeuro ds007286 (Yale), doi:10.18112/openneuro.ds007286.v1.0.8
- OpenNeuro ds002748
- OpenNeuro ds005917, doi:10.18112/openneuro.ds005917.v1.1.0
- OpenNeuro ds006731, doi:10.18112/openneuro.ds006731.v1.0.1
- ABIDE Preprocessed

`preprocessing/` holds the download and processing scripts (Windows). They need the MNI152 template files named in `preprocessing/templates/README.txt`.

## Before running the analysis scripts

The analysis scripts are the ones that were used. Only folder names and screen messages were made general for sharing. Paths that begin with `/path/to/project` stand for the working folder of the analysis: replace this text with your own folder first. The scripts also expect the subfolders that were used there, such as `yale/`, `abide/` and `scripts/`. The calculator, `simulations/` and `code/revision/` have no fixed paths. Scripts marked "yes" there look for the participant files under `results/` and `code/laptop_job2/` in this folder, where they were kept during the analysis.

## Plans fixed beforehand

`results/study*/PLAN_FROZEN_*.md` are the dated plans written before the analyses, with their SHA-256 checksums. Later checks are exploratory and are named as such in the paper.
