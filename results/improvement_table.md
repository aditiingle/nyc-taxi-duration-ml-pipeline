# Improvement Table

Linear Regression, RMSE in minutes on the 2025 test set. A negative delta means an improvement over the baseline.

| Data preparation step | Baseline score | New score | Delta (New - Baseline) |
| :--- | ---: | ---: | ---: |
| Cleaning | 27.58 | 6.39 | -21.19 |
| Transformation | 27.58 | 6.10 | -21.48 |
| Feature selection | 27.58 | 7.44 | -20.14 |

The RMSE went up at feature selection because that step removed the leakage columns (fares, metered distance, dropoff time), so 7.44 is the honest final score.
