# Study E: three additions. Settings written before running. 23 December 2026. EXPLORATORY.
All results are reported, whichever way they come out. No setting is changed after seeing a result (coding errors excepted, and listed).
E1 Range of formula 1. Random labels, sign-weighted score, p < 0.01, all features. Yale 100, 200, 400 people; ABIDE 100, 200, 400, 800 (equal groups);
   and the Yale depression sample (67 / 147). 200 draws each. Reported: observed mean and 2.5 to 97.5 percentiles;
   predicted 95% range = 2.5 to 97.5 percentiles of the formula over the random vectors u, pooled over 5 subsamples; share of draws inside it (target 95%).
E2 Below-chance check. ABIDE people, 3 groups of 66, 43, 23 with 46, 25, 12 random "patients" (as in the three cohorts), each group from one site.
   10 random site triples, 30 random label sets each. ComBat on everyone with diagnosis kept, all features, mean-difference and ridge.
   Reported for every triple: observed AUC, and formula 2 as in the paper (not the higher-order version). Finding repeats if the mean is below 0.50.
E3 Real signal plus leakage. Random labels, 100 / 100 people, Yale and ABIDE. In 200 random connections the patients are shifted by d SD (random sign), d = 0, 0.2, 0.4, 0.6.
   Ridge (penalty = number of selected features), 10-fold CV, p < 0.01 selection on everyone or inside training folds. 40 draws.
   Truth = AUC in the remaining people, given random labels and the same shift, after training on the 200 with selection in the 200.
