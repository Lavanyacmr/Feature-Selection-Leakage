# Study D: ablation and baselines. Settings written before running
23 December 2026. EXPLORATORY. No significance test is made and no result here replaces the main tests (Studies B and C), which are already known and null.
Real-diagnosis results for logistic regression with leaky / correct selection were already known (Yale 0.97 / 0.55; three cohorts 0.99 / 0.44).
All results are reported, whichever way they come out. No setting is changed after seeing a result; a coding error may be corrected and is then listed.

D1 Leakage ablation. Fisher-z connections, ridge with penalty = number of features, leave-one-site-out, AUC inside each held-out site.
  Correct pipeline: ComBat without diagnosis (training sites; held-out site corrected from its own features), selection p < 0.01 and scaling in training sites only.
  Then ONE step is made leaky: (a) scaling on everyone; (b) penalty chosen by the test AUC (7 values, 1e-3 to 1e3 times the default);
  (c) ComBat on everyone with diagnosis kept; (d) selection on everyone; (e) c and d together; (f) all four.
  Data: ABIDE, 8 sites x 40 people, RANDOM labels, 30 runs, patient shares equal (1/2), moderate (.20-.60), strong (.15-.85) as in Study A.
  Also once on the three depression cohorts with real diagnosis (descriptive).
D2 Ablation and baselines of formula 1. Yale (410) and ABIDE (871), random labels, 60 draws per setting, sign-weighted score.
  Total n 60, 100, 200, 400 (ABIDE also 800); alpha .05, .01, .001; all features, and a random 2,000 features.
  Compared: full formula; independent-features formula; average-correlation formula. Error = predicted - observed. Mean absolute error, bias, largest error.
  Time: formula against 100 simulated label draws, n = 200, all features.
D3 Ablation of formula 2, using the 14 stored site layouts of Study A (no new runs): full; without covariance term; without variance-scaling term;
  treating features as independent (effective number = real number).
D4 Model comparison. Selection p < 0.01 on everyone (leaky) against inside training folds (correct); scaling in training folds.
  Models, fixed settings, k = number of selected features: L2 logistic (C = 1/k), linear SVM (C = 1/k), ridge (penalty k),
  random forest (500 trees), neural network (one hidden layer, 32 units, L2 = 1, at most 300 iterations).
  Random labels: Yale and ABIDE, 100 / 100 people, 10-fold CV, 20 draws. Real diagnosis: Yale 10-fold CV x 10 repeats;
  three cohorts leave-one-cohort-out after ComBat without diagnosis. Scores averaged over repeats; 95% interval from 2,000 bootstrap resamples of people
  (does not include the variation from refitting). Also age + sex + motion alone (Yale), age + motion alone (three cohorts). Chance = 0.50.
D5 Heat map of formula 1 against total n and alpha: ABIDE correlations, and independent features. No observed data.
