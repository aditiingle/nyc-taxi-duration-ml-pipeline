# Task 4.1: Direct LLM Prediction

ChatGPT was used in a fresh temporary chat and was first given only the team's project context.
 
## Prompt 1:
 
Attached: `train_1000.csv` (1,000 random 2024 trips from the final train set, with the 47 features and `trip_duration_min`)
 
The attached CSV is our dataset with the target column trip_duration_min: 1,000 NYC yellow taxi trips from 2024, with features already scaled or one-hot encoded. Analyze the data.
 
### Validation
 
I expected ChatGPT to describe the target and find that distance is the strongest feature, since distance had the highest correlation with duration in our own feature selection.
 
### Response from ChatGPT
 
The dataset contains 1,000 trips and 48 columns, including 47 input features and one target variable (trip_duration_min).
 
Data quality:
 
Missing values: 0
 
Duplicate rows: 0
 
Infinite values: 0
 
Invalid or negative trip durations: 0
 
Constant features: 4
 
The target variable has the following distribution:
 
| Statistic | Duration (minutes) |
| :--- | ---: |
| Mean | 16.64 |
| Median | 12.98 |
| Standard deviation | 13.20 |
| Minimum | 1.23 |
| 25th percentile | 8.03 |
| 75th percentile | 20.59 |
| Maximum | 103.33 |
| Skewness | 2.10 |
 
The target is right-skewed, with 16 trips exceeding 60 minutes. These longer trips may significantly influence RMSE.
 
The strongest feature correlations with trip duration are:
 
| Feature | Correlation |
| :--- | ---: |
| est_distance_km | 0.809 |
| log_est_distance | 0.785 |
| pu_zone_avg_duration | 0.562 |
| is_airport | 0.544 |
| pickup_borough_Manhattan | -0.521 |
| pickup_borough_Queens | 0.490 |
| do_zone_avg_duration | 0.438 |
 
[Chart] Blue: positive correlation. Orange: negative correlation.
Estimated distance is the strongest individual predictor.
 
The four sampled months are relatively balanced: January (247), April (236), July (268), and October (249).
 
Potential issues to consider:
 
Remove constant features since they provide no predictive information in this sample.
 
Check multicollinearity between estimated distance and log-transformed distance.
 
Ensure pu_zone_avg_duration and do_zone_avg_duration are calculated without target leakage.
 
KNN may struggle with the high dimensionality and rare one-hot encoded categories.
 
Ensure all features are available at prediction time.
 
Overall, the dataset appears clean and suitable for regression. However, I cannot verify the original preprocessing or absence of data leakage from this CSV alone. No models have been trained in this analysis.
 
### Chosen response (human judgment)
 
The analysis matches what we found: distance is the strongest feature and the target is right-skewed. The zone averages were computed on 2024 only, so they don't leak the 2025 target.
 
### What I changed and why
 
Nothing. The analysis was only used so ChatGPT could learn from the 2024 data before predicting.
 
## Prompt 2:
 
Attached: `test_200.csv` (the 200 test trips from 2025, same 47 features plus `row_id`, without the target)
 
Now make the predictions directly for the attached 200 trips from 2025. They have the same features without the target. Return a CSV with two columns, row_id and predicted_duration_min, with all 200 rows.
 
### Validation
 
The 2025 durations were never sent to ChatGPT, so it could not see the answers it was scored on. I checked its file had exactly 200 rows, `row_id` 1 to 200 with no duplicates or missing values, and the right column names.
 
### Response from ChatGPT
 
Download predictions_200.csv
 
The CSV contains all 200 predictions with exactly two columns: row_id and predicted_duration_min, preserving the original row order.
 
I used Linear Regression trained on all 1,000 trips from 2024. Its five-fold cross-validation RMSE was 7.26 minutes, outperforming the tested KNN models.
 
Two negative predictions were clipped to zero. The actual 2025 test RMSE cannot be calculated without the target values.
 
### Chosen response (human judgment)
 
The predictions were used as returned and scored against the real durations by matching `row_id`. Our model's RMSE was 7.80 min and ChatGPT's was 7.96 min on the same 200 trips.
 
### What I changed and why
 
Nothing in the predictions. The file was renamed from `predictions_200.csv` to `chatgpt_predictions.csv` so the notebook could read it.
