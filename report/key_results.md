# Key results

All numbers come from the executed notebooks. Figures are in `figures/`. The full write-up is `project_journey.pdf`, built by `build_report.py`.

## Main project (one tower, test set)

| Target | Model | MAE | MSE | R² | Prediction per row (ms) |
|---|---|---|---|---|---|
| Power | Random Forest | 0.1097 | 0.0555 | 0.9996 | 0.058 |
| Power | Stacking | 0.1118 | 0.0396 | 0.9997 | 0.293 |
| Power | XGBoost | 0.1211 | 0.0499 | 0.9997 | 0.006 |
| Power | SVR | 0.3556 | 0.6872 | 0.9955 | 0.644 |
| Power | KNN | 0.4866 | 0.8118 | 0.9947 | 0.047 |
| Rate | Stacking | 0.0235 | 0.0055 | 0.9978 | 0.332 |
| Rate | Random Forest | 0.0261 | 0.0073 | 0.9971 | 0.053 |
| Rate | XGBoost | 0.0264 | 0.0069 | 0.9973 | 0.002 |
| Rate | SVR | 0.0540 | 0.0509 | 0.9800 | 0.238 |
| Rate | KNN | 0.0777 | 0.0530 | 0.9792 | 0.023 |

- Best overall: XGBoost (average place 2.00), then Random Forest (2.25)
- Biggest gain from tuning: SVR power MAE -64%, XGBoost power MAE -48.7%

## Hybrid network (tower, drone, satellite, test set)

| Target | Model | MAE | MSE | R² | Prediction per row (ms) |
|---|---|---|---|---|---|
| Power | Stacking | 0.3917 | 3.4306 | 0.9560 | 0.110 |
| Power | XGBoost | 0.4332 | 4.5642 | 0.9437 | 0.004 |
| Power | Random Forest | 0.5727 | 5.1619 | 0.9323 | 0.027 |
| Power | KNN | 2.5456 | 52.9921 | 0.5307 | 0.011 |
| Power | SVR | 2.8668 | 27.7851 | 0.7777 | 0.451 |
| Rate | Random Forest | 0.1098 | 0.0852 | 0.9916 | 0.026 |
| Rate | Stacking | 0.1135 | 0.1192 | 0.9882 | 0.094 |
| Rate | XGBoost | 0.1340 | 0.1346 | 0.9867 | 0.002 |
| Rate | KNN | 0.2872 | 0.2731 | 0.9730 | 0.021 |
| Rate | SVR | 0.3338 | 0.3543 | 0.9649 | 0.281 |

- Best overall: XGBoost (average place 1.75)
- Adding the serving platform as an input: XGBoost power MAE 0.4614 to 0.0252 (-94.5%), Random Forest 0.5575 to 0.0778 (-86.1%)

## Real-time bus journey (1000 steps)

| Model | Power MAE | Power R² | Rate MAE | Rate R² | Power time per step (ms) |
|---|---|---|---|---|---|
| Stacking | 0.1883 | 0.9802 | 0.2743 | 0.9334 | 108.4 |
| XGBoost | 0.1996 | 0.9721 | 0.2967 | 0.9178 | 0.30 |
| Random Forest | 0.3589 | 0.9731 | 0.2658 | 0.9388 | 31.5 |
| KNN | 2.0734 | 0.5049 | 0.5385 | 0.8656 | 0.27 |
| SVR | 2.2146 | 0.7328 | 0.7151 | 0.8055 | 1.23 |

- Best for live use: XGBoost (ranked 1st). It is nearly as accurate as Stacking and about 300 times faster
- Every model's largest errors are near handovers
