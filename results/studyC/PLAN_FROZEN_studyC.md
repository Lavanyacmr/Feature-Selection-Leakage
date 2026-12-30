# Study C: settings fixed before patients and controls were compared
Written 23 December 2026. Known at this point: scan quality, motion, age and group counts. ds002748 results were known from earlier work.
Visual check: 92 new scans, shuffled, group hidden: all aligned.

Sample: ds002748 F32 patients against controls; ds005917 MDD against HC; ds006731 MDD against HV. Excluded: mean FD > 0.2 mm; > 20% of volumes
with FD > 0.5 mm; < 150 regions with signal. Missing age: replaced by the training-cohort mean (used only in harmonisation).
Duplicates: pairs across people with connectivity similarity far above the rest are flagged; the second of the pair is removed.

Main analysis (one secondary-level test, p < 0.05, one-sided):
  Ledoit-Wolf correlation of the cleaned 160-region series; tangent space, log-Euclidean reference from the two training cohorts.
  Fold-wise ComBat without diagnosis: feature means, age slope and variances from training cohorts; the held-out cohort's own shift and scale from its features only.
  L2 logistic regression, C = 1e-4 ... 1e2 (7 values), chosen by leaving one training cohort out (summed log-loss).
  Leave one cohort out. AUC inside each held-out cohort, averaged with weights patients x controls. 1,000 within-cohort label permutations, seed 2026.
  Bootstrap 95% interval: 2,000 resamples of people within cohort and group.
Descriptive, no test: AUC by cohort; no harmonisation; ComBat with diagnosis fitted on everyone (leaky); Fisher-z features;
  Fisher-z with p < 0.01 selection on everyone (leaky) or on training cohorts; first 225 s only; age and motion alone.
Not possible: the 6-parameter ablation (raw region series of ds002748 are not in the upload) and a tangent space from the unshrunk covariance
  (90 volumes for 160 regions).
Reported whatever the result.
