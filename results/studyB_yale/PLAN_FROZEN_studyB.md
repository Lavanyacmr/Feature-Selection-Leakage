# Study B: final analysis settings, fixed before any diagnosis or symptom score was compared with brain data
Written 22 December 2026, after both authors agreed (reported by Lavanya V on 22 December 2026).
Known at this point: group counts, age, sex, motion, mean and spread of the symptom score, and results with random labels only.

Two main tests, each significant at p < 0.025 (one-sided permutation p).
Exclusions for both: mean FD above 0.2 mm or missing; more than 10 flat regions; missing score. sub-pa1324 and sub-pa3016 look
like one person scanned twice (similarity 0.50; the next highest pair is 0.35): sub-pa3016 is removed.

B1 Diagnosis. Patients: depressive episode = 1, no bipolar disorder, no psychotic episode or schizophrenia. Controls: no listed condition.
  Tangent-space features from the shrunk correlation of both runs; reference (log-Euclidean mean), feature mean and SD from training folds.
  L2 logistic regression, C = 1e-4 ... 1e2 (7 values), inner stratified 5-fold on log-loss. The inner folds reuse the outer training reference.
  AUC per repeat from pooled out-of-fold log-odds, 10 stratified folds, averaged over 20 repeats. Seeds 1000 + repeat (outer), 101000 + repeat (inner).
  1,000 label permutations of the whole pipeline with 5 repeats each (null repeats 1 to 5), seed 2026.
B2 Symptom severity. All participants with a BSI depression raw score, any diagnosis. Same features. Ridge regression, 15 penalties (1e-2 to 1e5),
  age, sex and mean FD removed from the score inside training folds, as for ds002748. Pearson r between predicted and observed (adjusted) score,
  10 folds, 20 repeats; 1,000 permutations with 5 repeats each.
Secondary, no claim of proof: Fisher-z features; age, sex and FD alone (B1); B1 after removing age, sex and FD from the features inside folds;
  balanced accuracy, sensitivity, specificity, Brier score; Spearman r (B2); bootstrap 95% intervals (2,000 resamples of people);
  leaky feature selection beside the leak-free result. "Current episode only" is dropped: 13 people.
All results are reported whatever they show.

Correction made before any result was computed: the outer 10 folds are plain random folds (KFold, same seeds), not stratified.
Reason: folds that are stratified on the real labels are not exchangeable with permuted labels, which would bias the permutation test.
The inner folds stay stratified on the labels in use.
