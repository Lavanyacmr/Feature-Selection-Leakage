# Leakage calculator

How high can the AUC go with **no real signal**, if features are chosen using all participants before cross-validation?

Companion to: Lavanya V, Ashok Kumar T A, *Feature-selection leakage in automated depression detection using MRI: a predictive formula for correlated features* (manuscript in preparation).

It uses the feature-selection formula of Section 3.1 only. It does not cover leaky harmonisation (ComBat).

## Which version to use

| Version | Features | Use for |
|---|---|---|
| Web page, `index.html` | Assumed independent | Independent features only. **Too high for brain connections.** |
| Python, with `--data` | Correlation taken from your own data | Brain connectivity and other correlated features |

## Python

Needs Python 3 and numpy (`pip install numpy`).

```
python leakage_calculator.py --patients 100 --controls 100 --features 12720 --alpha 0.01
python leakage_calculator.py --patients 100 --controls 100 --alpha 0.01 --data features.csv
```

The second command uses the correlation between your own features (rows = people, columns = features, numbers only). No diagnosis is needed. It also prints the value for independent features, for comparison.

## Accuracy of the version that uses data

- **Real connectivity, random labels (54 settings in the paper):** mean absolute error 0.015, largest 0.048, usually slightly low.
- **Simulated features:** close for independent and weakly correlated features. When a few very strong patterns dominated the features, it was up to about 0.07 too low.

## Limits

- It covers one form of leakage: univariate selection at a p-value threshold on everyone, with a sign-weighted score that is not cross-validated.
- It gives expected values, not strict limits. A trained classifier can exceed them, and single studies vary around them.
- A lower result does not prove that a study leaked, and a higher one does not rule leakage out.
