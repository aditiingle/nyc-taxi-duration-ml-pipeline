# Task 3.2: Cleaning Part 2

By: Adja B

## Prompt 1: Bad distances

My taxi datasets contain trip_distance in miles and an estimated zone-to-zone distance est_distance_km. Some trips have a trip_distance of 0 or less even though they have a normal duration. What should I do with these trips when cleaning the data for trip duration prediction?

Plain text, code in code blocks, short answers.

My expected answer: Drop them, because a trip that lasts several minutes but has no distance is probably a meter or GPS error. Filling them with est_distance_km would not work for same-zone trips, since their estimated distance is 0.

### Validation

Using the filtering approach from Lab 5, I removed trips with a trip_distance of 0 or less. This removed 3,451 rows from train and 6,138 rows from test, leaving 385,332 and 363,316 rows respectively. Both datasets still have 38 columns.

### Response from Claude

It depends on whether trip_distance is a model feature. I recommend using only est_distance_km, since trip_distance isn't known at pickup. In that case, don't drop trips just because trip_distance is 0 or less. Their duration (your target) looks normal, and a bad odometer reading doesn't affect your features.

If your setup does use trip_distance, treat values of 0 or less as missing, add a flag column, and impute with est_distance_km × 0.621371 to get miles. Straight-line estimates usually understate road distance, so you could multiply by the median ratio of actual to estimated miles, computed from valid 2024 training trips only.

Check negative values separately, because they may be refund or correction records, often with negative fares too. Drop those from training if they look like reversals or duplicates. Zero distance with the same pickup and dropoff zone, or with a very high fare, may be a real waiting, round or negotiated-fare trip, so inspect a sample before deciding.

Also check that est_distance_km is valid for these rows, especially same-zone trips and zones 264 and 265. Whatever rule you choose, don't remove 2025 test rows at this step, so RMSE stays comparable.

### Response from ChatGPT

A negative trip_distance is invalid, while a zero distance may indicate a recording error or a trip with little movement.

For trips with a normal duration and an estimated distance greater than zero, replace invalid trip_distance values with est_distance_km converted to miles.

```python
mask = (df["trip_distance"] <= 0) & (df["est_distance_km"] > 0)

df.loc[mask, "trip_distance"] = df.loc[mask, "est_distance_km"] / 1.609344
```

For trips where both distances are invalid or zero, consider removing them or treating the distance as missing.

Apply the same cleaning rules to both training and testing datasets.

Note that actual trip_distance is only known after the trip ends. If predicting duration before pickup, use est_distance_km instead to avoid data leakage.

### Chosen response (human judgment)

Neither LLM suggested dropping these trips, which is different from my expected answer. ChatGPT suggested replacing bad trip_distance values with est_distance_km converted to miles. Claude suggested not using trip_distance as a feature at all, and filling it with est_distance_km only if we do use it. Both warned that trip_distance is only known after the trip ends. I chose ChatGPT's response because it applies the same rule to both train and test, and its code was shorter and easier to follow.

### What I changed and why

I dropped the trips instead of filling them, because our cleaning plan removes them and est_distance_km is 0 for same-zone trips, so filling would not fix those rows. Filling with an estimate would also make step 6 (speed) use a made-up distance. I applied the same filter to train and test so the cleaning is consistent with Task 3.1. I did not add a flag column. I noted the leakage warning about trip_distance for the modeling step, since it should probably not be used as a feature.

## Prompt 2: Too fast

I'm predicting NYC taxi trip duration in minutes. I can compute the speed of each trip in mph as trip_distance / (trip_duration_min / 60). What maximum speed would you use to remove impossible trips?

Plain text, code in code blocks, short answers.

My expected answer: Around 100 mph, since a taxi in NYC can't realistically go faster than that, even on highways. Trips above that are errors in either the distance or the timestamps.

### Validation

Using the filtering approach from Lab 5, I removed trips with an average speed above 100 mph. This removed 14 rows from train and 35 rows from test, leaving 385,318 and 363,281 rows respectively. Very few trips were above 100 mph, which shows this step only removes clear errors.

### Response from Claude

I'd use 65 mph. This is an average over the whole trip, including pickups, lights and traffic, so a taxi in NYC should very rarely exceed it, even on late-night airport or out-of-town runs. It's a judgment call, so plot the speed distribution of your 2024 data and check how many trips fall above 50, 65 and 80 mph.

Apply it only when trip_distance is positive, since zero or missing distances are a separate problem. A maximum speed mainly catches durations that are too short or distances that are too large. It won't catch very long durations, such as a meter left running, so also consider a duration cap or a minimum speed, being careful not to remove real traffic jams.

Speed is calculated from the target, so never use it as a feature. For the same reason, use it to clean training data only. Keep the 2025 test set unchanged across your comparisons, or if you must exclude impossible records there, define that rule before modelling and apply it to every model, including the baseline.

### Response from ChatGPT

I would use a maximum average speed of 80 mph. NYC's default speed limit is 25 mph, so an average trip speed above 80 mph is extremely unlikely, even for highway trips.

```python
df = df[df["trip_duration_min"] > 0].copy()

df["speed_mph"] = df["trip_distance"] / (df["trip_duration_min"] / 60)

df = df[df["speed_mph"] <= 80]
```

Apply the same threshold to both datasets. This is a conservative cleaning threshold, not an official TLC requirement.

Remove speed_mph before training Linear Regression and KNN because it is calculated using the target variable (trip duration) and would cause data leakage.

### Chosen response (human judgment)

Claude suggested 65 mph and ChatGPT suggested 80 mph, both lower than my expected 100 mph. Both agreed that speed must not be used as a feature because it is calculated from the target. I chose ChatGPT's response because it applies the same threshold to both datasets and gives clear filtering code.

### What I changed and why

I kept 100 mph instead of 65 or 80 to be more lenient, so I only remove trips that are clearly impossible and keep fast late-night highway trips. I did not create a speed_mph column, I computed the speed directly inside the filter so no extra column ends up in the data. I did not need ChatGPT's first line (duration > 0) because Task 3.1 already removed durations under 1 minute, so there is no division by zero. Step 5 already removed zero distances, which matches Claude's advice to apply this only to positive distances.

## Prompt 3: Too slow

Some taxi trips in my data are very slow, under 1 mph, and last a long time. Should I remove very slow trips, and how do I avoid removing real trips that were just stuck in traffic?

Plain text, code in code blocks, short answers.

My expected answer: Only remove trips that are both very slow (under about 0.5 mph) and long (over about 45 minutes), because those are probably meters left running. Short slow trips can be real traffic, so they should stay.

### Validation

Using the filtering approach from Lab 5, I removed trips that were both slower than 0.5 mph and longer than 45 minutes. This removed 23 rows from train and 37 rows from test, leaving 385,295 and 363,244 rows respectively.

### Response from Claude

Remove only the implausible ones, not everything under 1 mph. Speed alone can't separate a traffic jam from a meter left running, so combine it with duration and distance.

A reasonable starting rule is to drop a training trip if its speed is under 1 mph and it lasts more than 60 minutes. Also consider dropping trips over about 3 hours whatever their speed, unless the distance justifies it. These thresholds are judgment calls, so check them against your 2024 data.

To protect real traffic trips, keep short slow ones, since 0.5 miles in 20 or 30 minutes can happen in Midtown. Before dropping a long slow trip, compare est_distance_km with trip_distance. If the zones are far apart but trip_distance is near zero, the distance is probably wrong and the duration may be fine. Also compare the duration with other trips for the same zone pair and hour. If similar trips often take that long, keep it.

Inspect a sample of the flagged rows and report how many you removed. If it's only a tiny share, check how much RMSE changes anyway, because a few very long durations can have a large effect.

As before, don't apply this filter to the 2025 test set, since it depends on the actual duration. Real traffic delays are part of what your model is being tested on.

### Response from ChatGPT

I would not remove trips solely because their average speed is below 1 mph. Traffic congestion, road closures, and waiting times can cause genuinely slow trips.

Instead, flag trips that combine an extremely low speed with an unusually long duration. For example, below 1 mph and longer than 120 minutes.

```python
suspicious = (
    (df["speed_mph"] < 1) &
    (df["trip_duration_min"] > 120)
)

df[suspicious].describe()
```

Inspect these trips before removing them. The 120-minute threshold is a suggested starting point, not an official rule.

Keep legitimate slow trips so the model learns realistic traffic conditions. Avoid removing difficult but valid trips from the test dataset, as this could artificially improve RMSE.

### Chosen response (human judgment)

Both LLMs agreed with my expected answer that slow trips should only be removed when they are also long, so short trips stuck in traffic are kept. Claude suggested under 1 mph and over 60 minutes, and ChatGPT suggested under 1 mph and over 120 minutes. I chose Claude's response because it explains better how to tell a traffic jam from a meter left running, and its duration limit is closer to mine.

### What I changed and why

I used under 0.5 mph and over 45 minutes. The lower speed limit makes the rule stricter about what counts as "not moving", so fewer real traffic trips are removed, while 45 minutes still catches meters left running. I did not use Claude's extra 3-hour cap because Task 3.1 already removed trips over 240 minutes. I did not compare each trip with other trips for the same zone pair and hour, because that is more complex than our one-line-per-step rule. I applied the filter to both train and test to stay consistent with Task 3.1.

## Prompt 4: IQR outliers

After removing impossible durations and speeds, trip_duration_min and trip_distance are still skewed to the right. Should I remove outliers with the IQR method? Should I use the raw values or log1p, which multiplier, and should the fences come from the training set only?

Plain text, code in code blocks, short answers.

My expected answer: Yes, but on log1p because both columns are skewed. Use a wide multiplier like 3 instead of 1.5 so real long trips like airport runs and traffic jams are kept. The fences should come from train only and be reused on test so the test data doesn't influence the cleaning.

### Validation

Using the IQR method from Lab 7 on log1p values with 3 × IQR fences calculated from train only, I removed 0 rows from train and 0 rows from test for trip_duration_min, then 96 rows from train and 83 rows from test for trip_distance. This left 385,199 and 363,161 rows respectively. No durations were removed because Task 3.1 already kept only trips between 1 and 240 minutes, which is inside the 3 × IQR fences.

### Response from Claude

I wouldn't do it automatically. Long airport and traffic trips are real, and your model will face them in 2025. Treat IQR as an experiment and keep it only if it helps on a validation set held out from 2024 and left unfiltered by IQR.

If you use it, compute the fences on log1p values, because on raw skewed data it cuts many legitimate long trips. I'd start with a multiplier of 3 and compare it with 1.5. On the log scale, 1.5 may also remove genuine very short trips, so check both tails.

Yes, take the fences from the training data only, and use them to filter training rows only. In particular, never filter the 2025 test set using duration or trip_distance, since neither is known at pickup.

Removing outliers and transforming variables are separate steps, so compare them separately. You can keep all plausible trips and apply log1p to est_distance_km and perhaps the target. If you log the target, convert predictions back with expm1 and calculate RMSE in minutes. A model fitted on the log target tends to underpredict the mean in minutes, so it may not improve RMSE even if the residuals look better.

### Response from ChatGPT

I would avoid using the standard IQR method (1.5 × IQR) on raw values because taxi distances and durations are naturally right-skewed. It could remove many legitimate long trips.

If you use IQR, I recommend:

Use log1p to reduce skewness before calculating the fences.

Use a conservative multiplier of 3 instead of 1.5.

Calculate the fences using the 2024 training set only.

Focus on upper outliers since impossible lower values have already been handled.

```python
import numpy as np

for col in ["trip_duration_min", "trip_distance"]:
    values = np.log1p(train[col])

    Q1 = values.quantile(0.25)
    Q3 = values.quantile(0.75)
    IQR = Q3 - Q1

    upper = np.expm1(Q3 + 3 * IQR)

    train = train[train[col] <= upper]
```

Keep the valid outliers in the test set to ensure a realistic RMSE evaluation.

Since you already removed impossible durations and speeds, I would treat IQR removal as an optional preprocessing experiment and compare RMSE with and without it using the same test trips. The log transformation here is only used to calculate the fences, not to transform the model's target.

### Chosen response (human judgment)

Both LLMs matched my expected answer: use log1p, a multiplier of 3 instead of 1.5, and fences from the training set only. Both also said IQR removal should be treated as an optional experiment, which matches our plan where step 8 is optional. I chose ChatGPT's response because its code is the closest to what we need and it explains clearly that the log is only used to calculate the fences.

### What I changed and why

I wrote each column as plain lines instead of a loop, to follow our one-line-per-step rule. I used both the lower and the upper fence with .between() instead of only the upper fence, because very short distances can still be outliers after the earlier steps. I applied the 2024 fences to test as well, to stay consistent with how Task 3.1 cleaned both datasets. I did not use Claude's suggestion of a separate validation set or a log-transformed target, because transformations are a later step.

## Prompt 5: Missing values

My train (2024) and test (2025) datasets have missing values in passenger_count, RatecodeID, congestion_surcharge, Airport_fee, est_distance_km and the weather columns. How should I fill them without leaking information from the test set?

Plain text, code in code blocks, short answers.

My expected answer: Calculate the means from train only, after the other cleaning steps, and use those same means to fill both train and test. The mode might make more sense for passenger_count and RatecodeID because they are counts or categories.

### Validation

Using fillna() as learned in Lab 5, I filled the missing numeric values with means calculated from train only, after step 8. No rows were removed: train has 385,199 rows and test has 363,161 rows. After filling, there are 0 missing numeric values in both datasets, and trip_id is still unique in both.

### Response from Claude

Fit every fill value on 2024 only, then apply it unchanged to 2025. When tuning with a validation split, fit on the training part of that split.

passenger_count: fill with the training mode (likely 1), and treat 0 as missing too. RatecodeID is categorical: put missing and 99 in an "unknown" category. These gaps often occur together, so one missing flag is worth adding.

congestion_surcharge and Airport_fee: these are charges, so check whether they are known at pickup in your setup. If you keep them, use an "unknown" category or the training mode plus a flag. Don't assume missing means 0.

est_distance_km: first find out why it's missing. For zones 264 and 265, use the training median distance and add a flag. For other pairs, fix the zone lookup if you can. Don't derive it from trip_distance.

Weather: fill from the most recent earlier observation. Interpolation uses later readings, so avoid it. If precipitation is blank, check the source's documentation before assuming 0. Do this on the hourly weather table before joining.

```python
from sklearn.impute import SimpleImputer

cols = ["passenger_count", "est_distance_km"]
for df in (train, test):
    df.loc[df["passenger_count"] == 0, "passenger_count"] = float("nan")

imp = SimpleImputer(strategy="median", add_indicator=True)
X_train = imp.fit_transform(train[cols])
X_test = imp.transform(test[cols])
```

The median is used for both columns here, which for passenger_count will likely equal the mode.

### Response from ChatGPT

Calculate all replacement values using the 2024 training set, then apply those same values to both training and testing sets.

passenger_count: mode (most frequent value).

RatecodeID: mode, since it is categorical.

congestion_surcharge and Airport_fee: median, or zero if missing means no charge.

est_distance_km: median for the same pickup/drop-off zone pair, with the overall training median as a fallback.

Weather columns: median for numerical variables and mode for categorical variables.

```python
mode_cols = ["passenger_count", "RatecodeID"]

median_cols = [
    "congestion_surcharge", "Airport_fee",
    "est_distance_km"
] + weather_numeric_cols

for col in mode_cols + weather_categorical_cols:
    value = train[col].mode()[0]
    train[col] = train[col].fillna(value)
    test[col] = test[col].fillna(value)

for col in median_cols:
    value = train[col].median()
    train[col] = train[col].fillna(value)
    test[col] = test[col].fillna(value)
```

The code uses the overall median for simplicity. Define the weather column lists according to your dataset.

Never calculate separate medians or modes from the test set. Also, only include features available at prediction time.

### Chosen response (human judgment)

Both LLMs agreed with my expected answer that fill values must come from the 2024 training set only and then be reused on test. Both suggested the mode for passenger_count, which I also expected. For RatecodeID, ChatGPT suggested the mode and Claude suggested an "unknown" category. Both suggested the median instead of the mean for est_distance_km. For the weather, ChatGPT suggested the median and Claude suggested using the previous hour's value. I chose ChatGPT's response because it covers every column in my question and applies the same values to both datasets.

### What I changed and why

I filled all numeric columns with the 2024 means in one line, following our cleaning plan, instead of using a different method for each column. The weather columns had no missing values left, because the only trips without weather were the 5 train and 1 test pickups outside their file's month, which Task 3.1 already removed. The missing est_distance_km values are the trips in zones 264 and 265, which we keep and fill with the mean. I did not add missing-value flags or use SimpleImputer to keep the step simple. Using the mode for passenger_count and RatecodeID is a possible improvement we could test later.

## Cleaning summary

| Cleaning step | Train rows remaining | Test rows remaining | Train rows removed | Test rows removed |
|---|---|---|---|---|
| After Task 3.1 | 388,783 | 369,454 | 0 | 0 |
| Bad distances | 385,332 | 363,316 | 3,451 | 6,138 |
| Too fast | 385,318 | 363,281 | 14 | 35 |
| Too slow | 385,295 | 363,244 | 23 | 37 |
| IQR outliers (duration) | 385,295 | 363,244 | 0 | 0 |
| IQR outliers (distance) | 385,199 | 363,161 | 96 | 83 |
| Missing values | 385,199 | 363,161 | 0 | 0 |
| Total | 385,199 | 363,161 | 3,584 | 6,293 |

After the five cleaning steps of Task 3.2, I removed 3,584 rows (0.92%) from train and 6,293 rows (1.70%) from test. Both datasets still contain 38 columns, there are no missing numeric values left, and trip_id is still unique. Over all nine cleaning steps (Tasks 3.1 and 3.2), train went from 400,000 to 385,199 rows (3.70% removed) and test from 400,000 to 363,161 rows (9.21% removed).

## Slide note

- Bad distances removed: 3,451 train, 6,138 test.
- Too fast removed: 14 train, 35 test.
- Too slow removed: 23 train, 37 test.
- IQR outliers removed: 96 train, 83 test (all from distance, none from duration).
- Missing values filled with 2024 means (no rows removed).
- Train: 388,783 → 385,199 rows.
- Test: 369,454 → 363,161 rows.
- Kept 100 mph as the speed limit instead of the LLMs' 65 or 80 mph, to only remove trips that are clearly impossible.
