# Task 3.1 – Cleaning Part 1
By: Massimo R

## Prompt 1: Duplicates

My train and test taxi trip dataframes each contain 400,000 rows and 38 columns. Each trip has a unique trip_id. How should I identify and remove duplicate trip records if every trip_id is different?

Plain text, code in code blocks, short answers.

### Validation

Using drop_duplicates() as learned in Lab 5, I checked for duplicate records while excluding trip_id. Both train and test remained at 400,000 rows and 38 columns. No duplicates were found, and all trip IDs remained unique in both datasets.

### Response from Claude
Since `trip_id` is unique, it can't reveal duplicates. Compare every column except the ID instead.

**1. Detect exact duplicates (ignoring trip_id)**

```python
cols = [c for c in train.columns if c != "trip_id"]

dup_mask = train.duplicated(subset=cols, keep="first")
print(dup_mask.sum(), "duplicate rows")
```

**2. Inspect before dropping**

```python
train[train.duplicated(subset=cols, keep=False)].sort_values(cols).head(20)
```

**3. Remove them**

```python
train = train.drop_duplicates(subset=cols, keep="first").reset_index(drop=True)
```

**4. Near-duplicates (same trip logged twice with small differences)**

Use a narrower set of identifying columns, and round continuous values first:

```python
key = ["pickup_datetime", "dropoff_datetime",
       "pickup_latitude", "pickup_longitude",
       "dropoff_latitude", "dropoff_longitude"]

tmp = train[key].copy()
for c in ["pickup_latitude", "pickup_longitude", "dropoff_latitude", "dropoff_longitude"]:
    tmp[c] = tmp[c].round(4)

near_dup = tmp.duplicated(keep="first")
print(near_dup.sum())
train = train[~near_dup]
```

Adjust the column names to match yours.

**Notes**

- Do the duplicate check on train and test separately, but only drop rows from train. Removing rows from test can break the submission or evaluation.
- Check for train/test overlap too, since it can leak the target:

```python
overlap = train[cols].merge(test[cols], how="inner")
print(len(overlap))
```

- Genuine repeat trips are possible (e.g., a taxi at a busy stand with identical timestamps), so look at the flagged rows before deleting near-duplicates.

### Response from ChatGPT
A unique trip_id identifies the row. The same trip could still have been imported twice under different IDs. Compare the original TLC fields, including both timestamps, location IDs, distance, and fare. If all 37 non-ID columns are original fields or values derived consistently from them, you can use all 37 for an exact-match check.

```python
trip_fields = train.columns.drop("trip_id").tolist()

def remove_duplicates(df, name):
    duplicates = df.duplicated(subset=trip_fields, keep="first")
    print(f"{name}: {duplicates.sum()} repeated rows removed")
    return df.loc[~duplicates].copy()

train = remove_duplicates(train, "Train")
test = remove_duplicates(test, "Test")
```

This keeps the first row and its trip_id in each matching group. Two trips sharing only pickup and drop-off zones are not enough to call them duplicates.


### Chosen response
Both of the LLMs agreed that trip_id should be excluded when I check for duplicates. I liked ChatGPT's response more because it removes the duplicates from both the train and test datasets. Its response was also easier to follow and seemed more simplified. 


### What I changed and why

I used drop_duplicates() instead of making a function. I did not like Claude's suggestion of removing near-duplicates because some trips could have similar attributes. I only removed exact duplicates while excluding trip_id and then I checked that the remaining trips IDs were still unique


## Prompt 2: Wrong dates

My taxi datasets contain tpep_pickup_datetime, year and month columns. The year and month columns represent the original monthly file each trip came from. How should I identify and remove trips whose pickup date does not match the original file's month or year?

Plain text, code in code blocks, short answers.

### Validation

Using .dt.month and .dt.year as learned in Lab 5, I compared the pickup dates with the original file's month and year. This removed 5 rows from train and 1 row from test, leaving 399,995 and 399,999 rows respectively. Both datasets still have 38 columns.

### Response from Claude
Convert the pickup column to datetime, then compare its year and month to the file's `year` and `month` columns.

**1. Parse and flag mismatches**

```python
import pandas as pd

for df in (train, test):
    df["tpep_pickup_datetime"] = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")

def mismatch_mask(df):
    p = df["tpep_pickup_datetime"]
    return (p.dt.year != df["year"]) | (p.dt.month != df["month"]) | p.isna()

print(mismatch_mask(train).sum(), "mismatched rows in train")
print(mismatch_mask(test).sum(), "mismatched rows in test")
```

`errors="coerce"` turns unparseable dates into NaT, and `p.isna()` flags them too.

**2. Inspect before removing**

```python
bad = train[mismatch_mask(train)]
print(bad.groupby(["year", "month"]).size().sort_values(ascending=False).head(10))
print(bad["tpep_pickup_datetime"].dt.to_period("M").value_counts().head(10))
```

**3. Remove from train**

```python
train = train[~mismatch_mask(train)].reset_index(drop=True)
```

**4. Test set: flag, don't drop**

```python
test["date_mismatch"] = mismatch_mask(test)
```

**Notes**

- Dropping rows from test can break the submission or evaluation, so keep them and flag or handle them separately.
- If `year` and `month` are strings, cast them first: `df["year"] = df["year"].astype(int)`.
- Trips that start at 23:5x on the last day of a month can occasionally land in the next month's file. Check the mismatched rows before deleting, and if they are only a few, consider allowing a tolerance of a day.

### Response from ChatGPT
Compare each pickup’s year and month with that row’s source-file year and month. Keep the trip only if both match. The code counts missing or invalid pickup timestamps separately and removes them because their dates cannot be verified.

```python
import pandas as pd

def keep_matching_pickups(df, name):
    pickup = pd.to_datetime(df["tpep_pickup_datetime"], errors="coerce")
    file_year = pd.to_numeric(df["year"], errors="raise")
    file_month = pd.to_numeric(df["month"], errors="raise")

    matches = (pickup.dt.year.eq(file_year) & pickup.dt.month.eq(file_month)).fillna(False)
    mismatch = pickup.notna() & ~matches

    print(f"{name}: {mismatch.sum()} file-date mismatches, "
          f"{pickup.isna().sum()} missing or invalid pickup timestamps")
    return df.loc[matches].copy()

train = keep_matching_pickups(train, "Train")
test = keep_matching_pickups(test, "Test")
```

### Chosen response
Both LLMs recommended comparing the month and year of the pickup timestamp with the original file's month and year. I chose ChatGPT's response because it removes mismatched records from both datasets. 


### What I changed and why
I simplified ChatGPT's code by directly filtering the dataframes instead of making a function. The pickup timestamp is already in the correct format so no conversion was needed. Year and month columns are already integers. I didn't follow Claude's suggestion of the one-day tolerance or keeping mismatched records in the test set


## Prompt 3: Impossible durations

I'm predicting NYC taxi trip duration in minutes. My training dataset has a minimum duration of -27.3 minutes and a maximum of 1966.83 minutes. My testing dataset has a minimum of -0.75 minutes and a maximum of 7145.3 minutes. How should I handle unrealistic trip durations, and what minimum and maximum duration thresholds would you recommend?

Plain text, code in code blocks, short answers.

### Validation

Using the filtering approach from Lab 5, I removed trips with durations under 1 minute or over 240 minutes. This removed 5,162 rows from train and 8,508 rows from test. The remaining durations range from 1 to 228.25 minutes in train and 1 to 233.32 minutes in test. 

### Response from Claude
Negative durations are always errors. Beyond that, set thresholds from domain sense plus the data's percentiles.

**Recommended thresholds**

- Minimum: 1 minute. Anything shorter is almost always a cancelled trip, a meter glitch, or a data error.
- Maximum: 180 minutes (3 hours). Even a long NYC trip, such as to JFK or Newark in heavy traffic, rarely exceeds that. Use 240 if you want to be more lenient.

**1. Verify the duration column against the timestamps**

```python
for df in (train, test):
    df["calc_dur"] = (df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
    print((df["calc_dur"] - df["trip_duration"]).abs().describe())
```

If they disagree, fix or recompute the target before filtering.

**2. Look at the distribution**

```python
print(train["trip_duration"].quantile([0, .001, .01, .05, .5, .95, .99, .999, 1]))
print((train["trip_duration"] <= 0).sum(), (train["trip_duration"] > 180).sum())
```

If the 99.9th percentile is well below 180, you can tighten the max.

**3. Filter train**

```python
MIN_DUR, MAX_DUR = 1, 180
train = train[train["trip_duration"].between(MIN_DUR, MAX_DUR)].reset_index(drop=True)
```

**4. Test set**

Flag the outliers instead of dropping them:

```python
test["dur_outlier"] = ~test["trip_duration"].between(MIN_DUR, MAX_DUR)
print(test["dur_outlier"].sum())
```

If your test set has labels and you are evaluating locally, you can filter it with the same thresholds and report metrics both ways. If it is a hidden or submission test set, keep all rows.

**Notes**

- Apply the same thresholds to both sets so the cleaning is consistent.
- Check for implausible speeds too, since a duration can look fine while the trip does not:

```python
speed = train["trip_distance"] / (train["trip_duration"] / 60)  # mph
train = train[speed.between(1, 80)]
```

- Consider training on `np.log1p(trip_duration)`. It reduces the influence of any long-duration outliers that remain.


### Response from ChatGPT
I’d start with an inclusive range of 1 to 180 minutes for typical NYC yellow taxi trips. Zero and negative durations are invalid. Trips under one minute or over three hours can be real, so treat those cutoffs as a project choice. Remove out-of-range rows instead of capping them, which would assign an artificial duration to the target.

Check how many training trips the rule removes before finalizing it. Then apply the same rule to testing and use the same retained test trips for every RMSE comparison. The resulting RMSE describes trips lasting 1–180 minutes.

Assuming your duration column is `trip_duration_minutes`:

```python
def filter_durations(df, name):
    minutes = df["trip_duration_minutes"]
    keep = minutes.between(1, 180, inclusive="both").fillna(False)
    print(f"{name}: {minutes.lt(1).sum()} below 1 min, "
          f"{minutes.gt(180).sum()} above 180 min, "
          f"{minutes.isna().sum()} missing")
    return df.loc[keep].copy()

train_clean = filter_durations(train, "Train")
test_clean = filter_durations(test, "Test")
```


### Chosen response
Both LLMs suggest taking out trips under 1 minute or over 180 minutes. Claude also suggested using 240 minutes as a more lenient upper limit. I chose ChatGPT's filtering approach because it applies the same cleaning rule to both train and test, but I will use Claude's alternative threshold of 240 minutes.


### What I changed and why
I changed the max duration from 180 to 240 minutes which can potentially help to keep valid longer trips. Both LLMs used incorrect column names, which I fixed and use trip_duration_min, which is the actual target column in our datasets. The code was also simplified by filtering both dataframes instead of making a function. I did not apply speed filtering or logarithmic transformation because I wanted this cleaning to focus on removing unrealistic trip durations first. 


## Prompt 4: Negative charges

My taxi trip datasets contain fare_amount and total_amount columns. What should I do with trips that have negative values in either of these columns when cleaning the data for trip duration prediction?

Plain text, code in code blocks, short answers.

### Validation

I filtered both datasets to keep only trips with non-negative fare_amount and total_amount values. This removed 6,050 rows from train and 22,037 rows from test. I checked both columns after filtering and confirmed that no negative charges remain in either dataset.

### Response from Claude
Drop them from train. Negative fares are refunds, disputes, or voided trips, so their duration and distance are often unreliable too.

**1. Count them**

```python
for name, df in (("train", train), ("test", test)):
    neg = (df["fare_amount"] < 0) | (df["total_amount"] < 0)
    print(name, neg.sum())
```

**2. Inspect first**

```python
neg_train = train[(train["fare_amount"] < 0) | (train["total_amount"] < 0)]
print(neg_train[["fare_amount", "total_amount", "trip_distance", "trip_duration"]].describe())
print(neg_train["payment_type"].value_counts())
```

Negative amounts are usually tied to payment type 3 (no charge) or 4 (dispute).

**3. Remove from train**

```python
train = train[(train["fare_amount"] >= 0) & (train["total_amount"] >= 0)].reset_index(drop=True)
```

**4. Test set: flag, don't drop**

```python
test["neg_fare"] = (test["fare_amount"] < 0) | (test["total_amount"] < 0)
```

**Notes**

- If the negative amount is just a sign error (e.g. fare is -8.50 but distance and duration look normal), you could use `abs()` instead of dropping. Only do this if the inspection step shows it is consistent.
- Also check for zero fares, since they are often cancelled trips:

```python
print((train["fare_amount"] == 0).sum())
```

- If fare columns won't be available at prediction time, don't use them as features. They leak trip information, since fare depends on duration and distance. Using them for cleaning is fine.


### Response from ChatGPT
Flag a trip if either amount is negative. A negative charge can reflect a refund or fare correction, so it doesn’t establish that the recorded duration is wrong. For duration prediction, keep flagged trips that pass your timestamp and duration checks. Exclude both final amounts and the flag from model inputs if you predict at pickup.

```python
for name, df in [("Train", train_clean), ("Test", test_clean)]:
    df["negative_charge"] = df["fare_amount"].lt(0) | df["total_amount"].lt(0)
    print(f"{name}: {df['negative_charge'].sum()} trips flagged")
```

### Chosen response
I liked Claude's response more because it recommends removing trips with negative charges, which matches my expected answer. ChatGPT suggested keeping these trips and flagging them instead.


### What I changed and why
I followed Claude's filtering code for both the train and test datasets instead of only the train dataset because I wanted the cleaning process to be consistent. I did not use abs() to correct negative charges because we don't know whether these values are actually sign errors. I also kept trips with zero charges because our cleaning rule only removes negative values


## Cleaning summary

| Cleaning step | Train rows remaining | Test rows remaining | Train rows removed | Test rows removed |
| --- | ---: | ---: | ---: | ---: |
| Before cleaning | 400,000 | 400,000 | 0 | 0 |
| Duplicates | 400,000 | 400,000 | 0 | 0 |
| Wrong dates | 399,995 | 399,999 | 5 | 1 |
| Impossible durations | 394,833 | 391,491 | 5,162 | 8,508 |
| Negative charges | 388,783 | 369,454 | 6,050 | 22,037 |
| **Total** | **388,783** | **369,454** | **11,217** | **30,546** |

After completing the four cleaning steps, I removed 11,217 rows
(2.80%) from train and 30,546 rows (7.64%) from test.
Both datasets still contain 38 columns.

## Slide note

- Duplicates removed: 0 train, 0 test.
- Wrong dates removed: 5 train, 1 test.
- Impossible durations removed: 5,162 train, 8,508 test.
- Negative charge filter: 6,050 train, 22,037 test removed.
- Train: 400,000 → 388,783 rows.
- Test: 400,000 → 369,454 rows.
- Used Claude's alternative maximum duration of 240 minutes
  instead of the recommended 180 minutes.
