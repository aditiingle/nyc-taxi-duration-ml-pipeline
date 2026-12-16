# Task 4.1: Direct LLM Prediction Results

## RMSE on the same 200 held-out 2025 trips

Test trips: `test.sample(n=200, random_state=42)`

| Predictor | Trained on | RMSE (min) |
| :--- | :--- | ---: |
| Our model (Linear Regression, 47 features) | 385,199 trips from 2024 | 7.80 |
| ChatGPT (its own Linear Regression) | 1,000 trips from 2024 | 7.96 |

## Result

Our model did slightly better because it was trained on about 385,000 2024 trips, while ChatGPT trained its own Linear Regression on only the 1,000 trips we gave it (and set two negative predictions to 0).

## Verification

We restarted the runtime and ran all cells, and both RMSEs matched. 2025 data was only used for scoring, and the real 2025 durations were never sent to ChatGPT.
