# Task 2.1 — Load and sample the taxi trips
By: Aditi Ingle

## Prompt 1:

I'm predicting NYC taxi trip duration. Each monthly file has about 3 million trips. Should I sample 100,000 per month (seed 42) before joining other data, or after?

### Validation

I think it would be better to sample the data before integrating because the trips data sets are very large and getting a 100,000 sample records per month from them still is a good representation of the original data. I'll validate the responses based on this. 

### Response from Claude

Sample before joining, but after cleaning each month. Filter out bad trips first so you keep exactly 100,000 usable rows, and compute any whole-month features (like trip counts per zone per hour) on the full data. Then sample and join the lookup tables such as weather and zones, which is much faster on 100,000 rows.

```python
df = df[(df.duration > 0) & (df.trip_distance > 0)]
sample = df.sample(n=100_000, random_state=42)
sample = sample.merge(weather, on="pickup_hour", how="left")
assert len(sample) == 100_000
```

Use left joins and check the row count after each one. The only time to sample after joining is when a join is meant to drop trips, so each month still ends up with 100,000.

### Response from ChatGPT

Sample 100,000 trips per month with seed 42 after basic data cleaning but before joining external datasets.

This reduces the number of rows processed during joins by approximately 96.7%, saving memory and computation time.

Recommended order:

Load data → Clean data → Sample → Join external data → Feature engineering → Chronological train/validation/test split.

```
df = df.sample(n=100_000, random_state=42)
```

Use left joins to preserve sampled trips and validate that joins do not introduce duplicate rows.

This assumes external datasets, such as weather and taxi zones, only enrich existing trips. If external data determines trip eligibility, sample after joining instead.

For 12 months, you will have 1.2 million trips, which is a reasonable starting point for model development.

### Chosen response (human judgment)

Both Claude and ChatGPT told me to sample before integrating so I'll use both the responses. Claude gave more about when its better to sample after joining but it doesn't apply because I haven't integrated any weather data right now. 

### What I changed and why

Didn't change anything in the response. I made use of the `df.sample(n=100000, random_state=42)` when I loaded all the yellow taxi trip files into dataframes and started sampling.

Both the responses mentioned I should clean the datasets before sampling, but because the cleaning process will come after integration, I'm choosing to not go with this. ChatGPT said 12 months but it should have been 4 months. I'll try to give it more context on the datasets I'm working on for the ML pipeline and the prediction tasks my team is working on.


## Prompt 2:

There is a cbd_congestion_fee in year 2025 months datasets, but its not in 2024 datasets, what should do with it? Can I just remove it?

### Validation

I think the LLMs will tell me to remove it because my prediction model can't depend on it if I can't train it on this attribute.

### Response from Claude

Yes, you can remove it. It's a payment field recorded after the trip ends, like fare and tolls, so it shouldn't be used to predict duration anyway. Filling it with 0 for 2024 would also be misleading.

The policy itself might still matter, though, since congestion pricing started on January 5, 2025 and may have changed traffic speeds in Manhattan. You can capture that with a simple flag instead:

```python
df = df.drop(columns=["cbd_congestion_fee"], errors="ignore")
df["congestion_pricing"] = (df.tpep_pickup_datetime >= "2025-01-05").astype(int)
```

Pairing that flag with a pickup or dropoff zone feature lets the model learn whether trips in the zone got faster.

### Response from ChatGPT

Yes, you can drop `cbd_congestion_fee` from the 2025 datasets before combining them with the 2024 datasets.

Since your target is trip duration, I recommend removing it because it is a fare-related feature that may not be available at prediction time and could introduce data leakage.

```
df = df.drop(columns=["cbd_congestion_fee"], errors="ignore")
```

Using `errors="ignore"` allows the same preprocessing code to work for both 2024 and 2025 datasets.

The NYC TLC introduced this column in 2025 to reflect new congestion pricing charges. Its absence in 2024 is expected, not a data quality issue.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nyc.gov\&sz=32)

TLC


However, congestion pricing may affect traffic and trip duration. You could later introduce a separate date-based feature to capture this policy change without using the actual fee.

For now, simply dropping the column is perfectly reasonable, assuming you are predicting trip duration before the trip begins.

### Chosen response (human judgment)

Both LLMs told me to drop the column, and I think I should. 

### What I changed and why
The LLMs told me that cbd_congestion_fee could affect the speed of traffic and so trip duration, but if I can't train on this attribute I have to rremove it from the test set. Also, I don't want to have this as a dimension in my model prediction because its a sudden change and I think people wouldn't decide to stop driving because of a congestion_fee right away. 


## Prompt 3:

My monthly taxi samples are stored in two dictionaries, trips_2024 and trips_2025, with month keys "01", "04", "07" and "10" as text. Each value is a dataframe of 100,000 rows with the same columns. I have 4 monthly taxi dataframes per year (100,000 rows each, same columns). What's a good way to combine them into one table per year, and how should I give each trip a unique ID across both years?

### Validation

I think I'll get concat becuse its easy to use this to connect the dataframes together.

### Response from Claude

Since your keys are already text, you can use them directly in the ID. Sorting the keys keeps the order fixed, so the IDs come out the same on every rerun.

```python
import pandas as pd

def combine_year(trips, year):
    parts = []
    for month in sorted(trips):
        df = trips[month].reset_index(drop=True).copy()
        df["trip_id"] = [f"{year}_{month}_{i:06d}" for i in range(len(df))]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)

train = combine_year(trips_2024, 2024)
test = combine_year(trips_2025, 2025)

assert len(train) == 400_000 and train.trip_id.is_unique
assert not set(train.trip_id) & set(test.trip_id)
```

Each trip gets an ID like 2024_07_000123, which is unique across both years and shows which month it came from.

### Response from ChatGPT

Use `pd.concat()` with the dictionary values to combine the monthly DataFrames. Sort the month keys to ensure consistent ordering and reproducible trip IDs.

```
import pandas as pddef combine_yearly_trips(trips, year):    df = pd.concat(        [trips[month] for month in sorted(trips)],        ignore_index=True    )    df.insert(0, "trip_id", year * 10**6 + df.index)    return dfdf_2024 = combine_yearly_trips(trips_2024, 2024)df_2025 = combine_yearly_trips(trips_2025, 2025)
```

Each yearly DataFrame will contain 400,000 rows, with unique IDs across both years.

| Year | First trip_id | Last trip_id |
| ---- | ------------- | ------------ |
| 2024 | 2024000000    | 2024399999   |
| 2025 | 2025000000    | 2025399999   |

Verify uniqueness across both years:

```
assert pd.concat(    [df_2024["trip_id"], df_2025["trip_id"]]).is_unique
```

This approach assumes fewer than one million sampled trips per year and consistent row ordering within each monthly DataFrame.

Keep `trip_id` as an identifier for tracking and joining, but exclude it from model training.

### Chosen response (human judgment)

I went with Claude's response because it gave me the code I needed to concat my 4 dataframes for each year. Also, Claude gave IDs that made it really easy to see which dataset the record came from with 2024_07_000123 I can easily see the month was 07.

### What I changed and why
I added a year and month column to also help with seeing which year and month the record came from, also I will not be using IDs in the modeling stage so I need these to be there.

