# Task 3.5 — Feature Selection Part 1
By: Jessie Rambeloson

## Prompt 1:

I am currently working on the feature selection to create our features list. I just listed the columns' standard deviations to detect any columns with a standard deviation close to 0 since they can't help, and here is the output:
pickup_service_zone_EWR             0.001611
pickup_borough_EWR                  0.001611
pickup_borough_Staten Island        0.004834
VendorID_6                          0.004834
dropoff_borough_Staten Island       0.014853
rate_nassau_westchester             0.048998
dropoff_service_zone_EWR            0.049860
dropoff_borough_EWR                 0.049860
rate_newark                         0.052139
rate_negotiated                     0.054011
pickup_service_zone_Unknown         0.054154
pickup_borough_Unknown              0.054154
dropoff_borough_Unknown             0.090653
dropoff_service_zone_Unknown        0.090653
pickup_borough_Brooklyn             0.111920
is_snowing                          0.135480
is_holiday                          0.154848
dropoff_borough_Brooklyn            0.194078
same_zone                           0.194865
pickup_service_zone_Boro Zone       0.212281
dropoff_borough_Queens              0.214273
pickup_borough_Queens               0.290587
rate_unknown                        0.294224
is_airport                          0.303496
dropoff_borough_Manhattan           0.305709
pickup_borough_Manhattan            0.314707
dropoff_service_zone_Boro Zone      0.322604
pickup_service_zone_Yellow Zone     0.337647
rate_standard                       0.345617
is_raining                          0.356136
dropoff_service_zone_Yellow Zone    0.357075
VendorID_2                          0.428030
month_10                            0.432102
month_7                             0.432907
month_4                             0.433830
is_weekend                          0.435230
hour_sin                            0.641919
hour_cos                            0.688198
weekday_cos                         0.698419
weekday_sin                         0.711955
snowfall                            1.000001
pickup_hour                         1.000001
wind_speed_10m                      1.000001
temperature_2m                      1.000001
est_distance_km                     1.000001
log_est_distance                    1.000001
pickup_weekday                      1.000001
relative_humidity_2m                1.000001
do_zone_avg_duration                1.000001
pu_zone_avg_duration                1.000001
passenger_count                     1.000001
rain                                1.000001

None of them have a standard deviation of exactly 0. How do I determine until which ones I should write down?

### Validation

Looking at the standard deviations printed, I think it is safe to write down the first 4 columns: `pickup_service_zone_EWR`, `pickup_borough_EWR`, `pickup_borough_Staten Island` and `VendorID_6`, simply because their standard deviations are well below 0.01, right before there is a sudden jump on dropoff `dropoff_borough_Staten Island`.

### Response from Claude

Std alone can't tell you where to stop, because it depends on scale and on how the column was built. Your continuous columns show 1.000001, so they were standardized, while the dummies are on their raw 0/1 scale. For a binary column the std is just sqrt(p(1-p)), so it is really a statement about prevalence p. Std 0.0016 means about 3 rows in 400,000 (p ≈ 0.0000025), while 0.05 means roughly 0.25% of rows.

A practical cutoff is to pick a minimum prevalence (for example 0.1% to 1% of rows, which is roughly std below 0.03 to 0.1) or use scikit-learn's VarianceThreshold on the unscaled data. Based on your list:

Drop for sure: pickup_service_zone_EWR, pickup_borough_EWR, pickup_borough_Staten Island, VendorID_6, dropoff_borough_Staten Island. These are essentially constant and, for KNN and linear regression, they add noise or an unstable coefficient.

Borderline, decide by prevalence and meaning: rate_nassau_westchester, dropoff_service_zone_EWR, dropoff_borough_EWR, rate_newark, rate_negotiated, pickup_service_zone_Unknown and pickup_borough_Unknown. These are rare but each flags a distinct trip type (Newark trips are long, for example), so they can matter more than their std suggests. A rare but strongly related-to-target feature is worth keeping; check this with the correlation to trip_duration_min, or the mean duration within the flag, on the training set only.

Keep everything from pickup_borough_Brooklyn (0.11) down.

Also note that many of these are redundant pairs: pickup_borough_EWR and pickup_service_zone_EWR are identical, as are the Unknown borough and service zone columns, so keep only one of each pair regardless.

A quick way to get a data-driven view:

```python
p = X_train.mean()  # prevalence for 0/1 columns
rare = p[(p < 0.005) | (p > 0.995)].sort_values()
corr = X_train[rare.index].corrwith(y_train).abs()
print(pd.DataFrame({"prevalence": rare, "abs_corr": corr}))
```

Drop the ones with both tiny prevalence and negligible correlation, and write down your threshold so the choice is reproducible. Compute it on train only and apply the same column list to test. Finally, since you will be comparing Linear Regression and KNN, remember that low variance is a weaker reason to drop for linear regression (it is harmless apart from instability) than for KNN, where noisy rare dummies distort distances only slightly. Feature selection by variance is a mild filter, so validate with the RMSE change.

### Response from ChatGPT

Don't use an arbitrary standard deviation threshold. Standard deviation depends on the feature's scale, so a value of 0.05 is not inherently bad.

For your project, I would use the following approach:

1. Remove features with exactly zero variance. None appear in your output.
2. Investigate very low-variance binary features. I would flag features with standard deviation below 0.05 for inspection, not automatically remove them.
3. Keep features with meaningful predictive information, even if they are relatively rare.

Based on your output, I would investigate these first:

```
low_variance_features = [    "pickup_service_zone_EWR",    "pickup_borough_EWR",    "pickup_borough_Staten Island",    "VendorID_6",    "dropoff_borough_Staten Island",    "rate_nassau_westchester"]
```

I would not automatically remove them. For example, EWR trips are rare but may have substantially different durations from ordinary NYC trips.

One important point: your continuous features have standard deviations around 1 because they appear to have been standardized. This makes their standard deviations incomparable to those of binary features.

My recommendation is to write down only the features with zero variance and the features you decide to remove after investigating their frequency and predictive contribution.

You can also use `VarianceThreshold` from scikit-learn, but remember that it uses absolute variance thresholds, not predictive importance.

Ultimately, **feature usefulness should be evaluated through validation RMSE**, not standard deviation alone.

### Chosen response

I chose ChatGPT's approach as my main guide because it pointed out that some features such as airport trips or out-of-town rates with a standard deviation around 0.05, can still be really useful for predicting trip duration, so we shouldn't drop them right away based only on standard deviation.

### What I changed and why

Both Claude and ChatGPT suggested flagging dropoff_borough_Staten Island ($\text{std} = 0.0149$), so I changed that by sticking strictly to a cutoff of $\text{std} < 0.01$ on the 2024 training set right before the numbers jump, so that only the four most extreme near-constant columns (`pickup_service_zone_EWR`, `pickup_borough_EWR`, `pickup_borough_Staten Island`, and `VendorID_6`) get flagged.

## Prompt 2:

I am working on the next step of our feature selection to build a list of weak candidate features (without dropping anything from our 52 allowed features yet). I just calculated the correlation between each feature and our target trip_duration_min on the 2024 training set, and here is the output sorted from strongest to weakest:

est_distance_km                     0.781288
log_est_distance                    0.763086
pu_zone_avg_duration                0.548970
is_airport                          0.543274
pickup_borough_Manhattan           -0.494537
pickup_borough_Queens               0.474538
pickup_service_zone_Yellow Zone    -0.458350
do_zone_avg_duration                0.455243
rate_standard                      -0.378687
dropoff_borough_Manhattan          -0.376021
dropoff_service_zone_Yellow Zone   -0.333507
dropoff_borough_Queens              0.232011
dropoff_borough_Brooklyn            0.231340
dropoff_service_zone_Boro Zone      0.228108
same_zone                          -0.157648
pickup_service_zone_Boro Zone       0.128981
pickup_borough_Brooklyn             0.117152
rate_unknown                        0.103722
hour_cos                           -0.097956
dropoff_borough_EWR                 0.094643
dropoff_service_zone_EWR            0.094643
rate_newark                         0.091458
rate_nassau_westchester             0.085616
dropoff_service_zone_Unknown        0.076936
dropoff_borough_Unknown             0.076936
relative_humidity_2m               -0.076155
temperature_2m                      0.073436
month_10                            0.060877
rate_negotiated                     0.054490
is_weekend                         -0.043576
weekday_sin                         0.040689
passenger_count                     0.040165
dropoff_borough_Staten Island       0.037591
VendorID_2                         -0.030526
pickup_weekday                     -0.029329
hour_sin                           -0.025479
wind_speed_10m                      0.020903
weekday_cos                        -0.016305
VendorID_6                          0.015971
is_holiday                         -0.015803
is_snowing                         -0.011915
snowfall                           -0.011738
pickup_hour                         0.007851
month_7                             0.007553
rain                               -0.003210
pickup_service_zone_Unknown         0.002403
pickup_borough_Unknown              0.002403
pickup_borough_Staten Island        0.002012
pickup_borough_EWR                  0.001818
pickup_service_zone_EWR             0.001818
is_raining                         -0.001537
month_4                             0.000002

I want to use a cutoff of |r| < 0.01 to flag weak features and combine them with the 4 near-constant columns I found earlier. Does |r| < 0.01 make sense here?

### Validation

Using |r| < 0.01 gives me the bottom 10 features (from pickup_hour down to month_4) since their correlations are basically zero, so I think it should make sense. Adding those to the 4 near-constant columns from earlier gives 11 unique features in weak, since 3 of the EWR and Staten Island columns overlap, and VendorID_6 stays in from the standard deviation check. I also noticed pickup_hour has a very low correlation compared to hour_cos, which makes sense because traffic doesn't just increase linearly from midnight to 11 PM.

### Response from Claude

Yes, 0.01 works as a flagging threshold. With 400,000 rows, the noise level for a correlation is about 1.96/sqrt(n) ≈ 0.003, so 0.01 is comfortably above chance and not so high that it flags useful features. It would flag these 10: pickup_hour, month_7, month_4, rain, is_raining, pickup_service_zone_Unknown, pickup_borough_Unknown, pickup_borough_Staten Island, pickup_borough_EWR and pickup_service_zone_EWR. is_snowing (0.0119) and snowfall (0.0117) sit just above the line, so they stay unflagged but are borderline.

Treat the flag as a weak-candidate list, not a drop list, because Pearson r only measures marginal linear association:

1. Some flagged columns are weak for structural reasons. pickup_hour is raw and cyclic (hour 23 is close to hour 0), so a linear correlation says little, and hour_sin and hour_cos carry the information. Hour also matters through interactions (rush hour on long trips), which r misses, and KNN can exploit those. Keep the hour features.

2. The month dummies are one group with a reference month (January). Dropping month_4 and month_7 but keeping month_10 would make the remaining dummy mean "October vs everything else". Decide on the whole group, and since your test year uses the same months, seasonality is worth keeping unless RMSE says otherwise.

3. For rare binary flags, r is shrunk by low prevalence. The EWR and Staten Island pickup flags are tiny, so their near-zero r mostly reflects rarity, which is the same reason they were near-constant. Those are the ones to combine with your variance list. Note that pickup_borough_EWR and pickup_service_zone_EWR are identical, as are the two Unknown pickup columns, so keep one of each pair at most.

4. rain and is_raining are redundant with each other, so one is enough. If both are weak, the pair can go together.

The safest rule is to put a feature on the final drop list only if it is both low-variance or low-prevalence and has |r| < 0.01, and to confirm the rest by the change in validation RMSE for Linear Regression and KNN. A quick check is to refit with the flagged set removed:

```python
weak = corr[corr.abs() < 0.01].index.tolist()
features_reduced = [f for f in features if f not in weak]
# compare CV RMSE (train only) for LR and KNN with features vs features_reduced
```

If RMSE is unchanged or better without them, drop them. For KNN, removing noisy features often helps more than for Linear Regression, so check the two models separately.

### Response from ChatGPT

Yes. Using \\(|r| < 0.01\\) is a reasonable cutoff for identifying features with almost no **linear correlation** with the target.

With your results, it flags these 8 features:

```
weak_correlation_features = [    "rain",    "pickup_service_zone_Unknown",    "pickup_borough_Unknown",    "pickup_borough_Staten Island",    "pickup_borough_EWR",    "pickup_service_zone_EWR",    "is_raining",    "month_4"]
```

Combining these with your 4 near-constant columns gives you an initial list of weak candidate features.

However, keep three limitations in mind:

1. Pearson correlation only measures linear relationships. A feature with low correlation can still have nonlinear predictive value, particularly for KNN.
2. Correlation does not account for interactions between features.
3. Some rare features, such as EWR indicators, may still be useful for specific trips despite their low overall correlation.

One important detail: your 4 near-constant columns may overlap with these 8 features. Use a set union to avoid duplicates.

```
weak_candidates = list(set(    weak_correlation_features + near_constant_features))
```

I would keep this list strictly as a list of candidates for investigation, not as a list of features to remove.

Your final decision should come from comparing validation RMSE with and without these features for both Linear Regression and KNN.

### Chosen response

I chose Claude's response as my main guide because it actually counted all 10 features below $\vert{}r\vert{} < 0.01$ accurately, whereas ChatGPT missed `pickup_hour` (0.007851) and `month_7` (0.007553) and only listed 8 features. At the same time, I kept ChatGPT's reminder to combine the low-correlation list and near-constant list using a clean set/deduplicated union so overlapping columns aren't counted twice.

### What I changed and why

Even though Claude suggested dropping columns that fail both variance and correlation, I didn't filter any features out of weak yet. For Task 3.5, our goal is just to collect all 11 candidates (std < 0.01 or ∣𝑟∣ < 0.01
∣r∣<0.01) into the weak list without permanently dropping anything from our 52 allowed features.