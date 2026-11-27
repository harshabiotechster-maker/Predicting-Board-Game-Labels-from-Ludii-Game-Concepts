# Predicting Board Game Labels from Ludii Game Concepts

How much can a game's rules tell you about it? This project predicts five properties of traditional board games from **463 game concepts** (rule indicators and simulated-play measurements) from the [Ludii General Game System](https://ludii.games/).

| Target | Task |
|---|---|
| Category | 6-class classification |
| Region | 21-class classification |
| OriginYear | Regression |
| BestAgent | 6-class classification |
| UCT win rate (%) | Regression |

## Results

Models were selected on 5-fold cross-validation (CV) over 318 training games, then scored on 80 holdout games.

| Target | Selected model | CV | Holdout | Baseline |
|---|---|---|---|---|
| Category | Random Forest | Acc 0.953, macro F1 0.896 | Acc 0.962, macro F1 0.967 | Acc 0.327 |
| UCT | Random Forest | RMSE 10.18, R² 0.451 | RMSE 9.55, R² 0.460 | RMSE 13.68 |
| Region | Extra Trees | Acc 0.427, macro F1 0.228 | Acc 0.400, macro F1 0.319 | Acc 0.206 |
| OriginYear | KNN (k=3) | RMSE 459.7, R² 0.065 | RMSE 649.0, R² 0.220 | RMSE 633.4 |
| BestAgent | SVM (RBF) | Acc 0.626, macro F1 0.281 | Acc 0.562, macro F1 0.172 | Acc 0.580 |

Baselines are the majority class (classification) or the target's standard deviation (regression), computed on all 398 games.

- **Category and UCT** are predictable from game concepts.
- **Region** beats the baseline but struggles on rare classes: 11 of 21 regions have fewer than ten games.
- **OriginYear** is weak. A few ancient games dominate the squared error, and CV and holdout results differ widely.
- **BestAgent** shows little gain over always predicting Alpha-Beta, and falls below that baseline on the holdout set.

![Cross-validation versus holdout performance](figures/cv_vs_holdout.png)

## Approach

1. **Data preparation:** dropped `GameName` and `OutcomeUniformity` (missing in 395 of 398 rows); median imputation for the other 24 missing values.
2. **Exploration:** IQR and PCA-distance outlier checks, PCA, t-SNE, and K-means (k=8, chosen by silhouette score).
3. **Modelling:** Logistic/Ridge regression, Random Forest, Extra Trees, RBF SVM and KNN, tuned by grid search, plus a stacking ensemble.
4. **Leakage control:** imputation and scaling sit inside scikit-learn pipelines, refitted on each training fold.
5. **Interpretation:** impurity-based Random Forest feature importance.

![PCA and t-SNE projections](figures/dimension_reduction.png)

## Limitations and next steps

- Small dataset: one holdout game is worth 1.25 accuracy points.
- Accuracy was a poor selection metric for BestAgent; macro F1 with class weighting is a better choice.
- Impurity-based importance favours continuous features; permutation importance would be a useful check.
- Worth trying: gradient boosting, and a robust or log-scaled transform for OriginYear.

## Repository structure

```
├── ludii_label_prediction.ipynb   # full analysis with saved outputs
├── report/                        # written report
├── figures/                       # plots from the notebook
└── requirements.txt
```

## Running it

The dataset is not included. To re-run, place `GameData.csv` and `GameData_Predictions.csv` in the repository root, then:

```bash
pip install -r requirements.txt
jupyter notebook ludii_label_prediction.ipynb
```

The original run used Python 3.14 with random seed 42 and took about three minutes.

## Author

Harsha Padmanabhan
