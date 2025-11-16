# Regression & Regularization Lab — Diabetes Dataset

This lab explores multiple regression techniques and regularization on the `sklearn` Diabetes dataset.

## Contents
- `Diabetes_Regression_Lab.ipynb` — Full, runnable notebook with:
  - Data prep & exploration
  - Simple Linear Regression (one feature)
  - Multiple Linear Regression (all features)
  - Polynomial Regression (deg=2,3)
  - Ridge & Lasso with GridSearchCV for alpha selection
  - Visualizations (prediction line, parity plots)
  - Metrics table saved to `metrics_comparison.csv`

## How to Run
1. Open the notebook in Jupyter (VS Code, JupyterLab, or `jupyter notebook`).
2. Run all cells from top to bottom.
3. Plots will render inline. A final comparison table is displayed and also saved to CSV.

## Metrics
After execution, compare MAE, MSE, RMSE, and R² across models. A CSV is written to `metrics_comparison.csv` for convenience.

## Notes
- For polynomial features we scale with `StandardScaler(with_mean=False)` to support sparse expanded matrices.
- Ridge shrinks coefficients smoothly; Lasso can zero-out some coefficients (feature selection).
- Cross-validation (`GridSearchCV`) selects a good `alpha` for both Ridge and Lasso.
