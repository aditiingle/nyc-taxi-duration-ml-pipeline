# Task 2.6 — Assemble the integrated table and create the target
By: Jessie Rambeloson

## Prompt 1:

Here is our integration pipeline and the row counts after each join:

--- Integrating 2024 Train ---
Starting integration: (400000, 22)
After add_zones: (400000, 28)
After add_distance: (400000, 29)
After add_weather: (400000, 35)
After add_holidays: (400000, 37)
After add_target: (400000, 38)

--- Integrating 2025 Test ---
Starting integration: (400000, 22)
After add_zones: (400000, 28)
After add_distance: (400000, 29)
After add_weather: (400000, 35)
After add_holidays: (400000, 37)
After add_target: (400000, 38)

2024 Train Summary:
- Shape: (400000, 38) | Unique trip_id: 400000
- New nulls: pickup_borough (229), pickup_zone (1173), pickup_service_zone (1402), dropoff_borough (1807), dropoff_zone (1953), dropoff_service_zone (3760), est_distance_km (4290), weather cols (5 each), holiday_name (390072)
- FD violations: (PULocationID, DOLocationID) -> est_distance_km: 0 | PULocationID -> pickup_borough: 0

2025 Test Summary:
- Shape: (400000, 38) | Unique trip_id: 400000
- New nulls: pickup_borough (193), pickup_zone (772), pickup_service_zone (965), dropoff_borough (1749), dropoff_zone (906), dropoff_service_zone (2655), est_distance_km (3120), weather cols (1 each), holiday_name (390199)
- FD violations: (PULocationID, DOLocationID) -> est_distance_km: 0 | PULocationID -> pickup_borough: 0

Which checks prove the integration added or lost no rows and is correct?

### Validation

I expect both LLMs to confirm that the row count will remain at 400000 before and after every left join, verifying `trip_id` stays unique across all 400,000 rows, running functional dependency checks (`(PULocationID, DOLocationID) -> est_distance_km` and `PULocationID -> pickup_borough` having 0 violations), and accounting for every new null value (zones 264/265 having no polygon shape, out-of-month pickups having no weather match, and non-holiday dates having null `holiday_name`) prove the integration is accurate.

### Response from Claude

Three checks together prove no rows were added or lost: the row count stays at 400,000 after every join, the starting count matches the expected 4 months x 100,000, and unique trip_id equals 400,000. The count alone could hide one duplicated row offset by one dropped row, but unique trip_id equal to the row count rules out duplicates, so a constant count then means nothing was dropped either. For extra certainty you can assert that the set of trip_ids is identical before and after.

The two FD checks (PULocationID -> pickup_borough, and (PULocationID, DOLocationID) -> est_distance_km, both with 0 violations) show the lookup tables are keyed uniquely and the joins attached one consistent value per key. That is what protects against fan-out and mismatched values.

The new nulls are consistent with left joins where the key had no match. Holiday_name nulls are expected, since about 97.5% of trips are not on a holiday. The weather nulls (5 and 1) are minor gaps in the hourly data. The zone nulls are probably location IDs like 264/265 (unknown) that are absent from the zone lookup. The null counts differ across columns from the same join (pickup_borough 229 vs pickup_zone 1173), so check that those IDs are not mapped to placeholder values in some columns.

These checks prove structural correctness, not semantic correctness. Weather timestamp alignment, timezone handling and distance units still need a spot check on a few sample trips.

### Response from ChatGPT

Your results provide strong evidence that the integration preserved all rows and that the joins are structurally consistent.

The key checks are:

1. **Row count preservation:** Both datasets remain at 400,000 rows after every join. This proves that no rows were lost or added at any integration step, assuming the intermediate counts were measured correctly.
2. **Unique trip IDs:** Both datasets have 400,000 unique `trip_id` values. This confirms there are no duplicated trips after integration.
3. **Functional dependency checks:** Both checks report zero violations:
   - `(PULocationID, DOLocationID) → est_distance_km`
   - `PULocationID → pickup_borough`

   This confirms that identical location pairs always map to the same estimated distance and pickup locations always map to the same borough.
4. **Null checks:** The newly introduced nulls are quantified. These do not necessarily indicate incorrect joins. For example, missing zone mappings or distance estimates may result from unavailable reference data. Missing `holiday_name` values are expected for non-holidays.
5. **Weather nulls:** Only 1–5 missing values per weather column indicate very high coverage.

One additional check is important: verify that every join preserves the original set of `trip_id` values, not just the row count. Equal row counts alone cannot prove that one row wasn't dropped and another duplicated.

You can use:

```
assert len(df) == len(original_df)assert df["trip_id"].is_uniqueassert set(df["trip_id"]) == set(original_df["trip_id"])
```

Also, check that lookup tables have unique join keys before joining:

```
assert zones["LocationID"].is_uniqueassert weather["datetime"].is_unique
```

Adjust the keys to match your actual joins.

Overall, your results support the conclusion that integration preserved all 400,000 trips in both datasets, with no detected row multiplication, and that the tested functional dependencies hold. However, these checks do not prove that every joined value is semantically correct; reference-data accuracy and join-key correctness should also be validated.

### Chosen response (human judgment)

I went with both answers since they agreed on the main checks: making sure the row count stays at 400,000, all trip_ids remain unique, and 0 FD violations occur. They also both pointed out that we should check that the exact set of trip_ids matches before and after joining, and Claude flagged the different null counts between pickup_borough and pickup_zone, which makes sense because zones 264 and 265 are missing different fields.

### What I changed and why

I did not need to change my main integration logic since assert len(out) == n_start, trip_id.is_unique, and the 0 FD violations already confirmed our 400,000 rows stayed intact. I double-checked Claude's point about the different null counts in pickup_borough vs. pickup_zone and confirmed it's just because zone 264 has a Borough ("Unknown") with a null Zone, while zone 265 has a Zone ("Outside of NYC") with a null Borough.

## Prompt 2:

Should we create the target trip_duration_min here, and should we remove any rows at this point?

### Validation

I think both LLMs will tell us to create trip_duration_min right now for both 2024 and 2025, while keeping all 400,000 rows without dropping anything yet, because our baseline model needs to train on the raw integrated dataset and the 2025 test set has to stay untouched.

### Response from Claude

Yes to the target, no to row removal.

Creating trip_duration_min during integration is fine because it is a deterministic transformation of two raw columns (dropoff minus pickup datetime, in minutes) and it keeps train and test built the same way. Do it before any cleaning so the baseline on raw data has a target to predict. Just make sure the timestamps are parsed as datetimes and keep the raw pickup and dropoff columns for now, since cleaning will need them.

```python
df["trip_duration_min"] = (
    df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]
).dt.total_seconds() / 60
```

Do not drop rows here. Your plan is to train a baseline on the raw data and then compare models after each cleaning step, so removing negative, zero or extreme durations now would contaminate the baseline and make the effect of cleaning impossible to measure. Integration should also be provably row-preserving, as your checks show. Leave the odd values (negative durations, very long trips, nulls) in place, just inspect them with describe() and a count of durations <= 0 or above, say, 180 minutes so you know what the cleaning step must handle.

One point for later: apply any row filtering to the training set only for fitting, and be careful about filtering the test set. Removing outlier trips from 2025 changes what you are evaluating, so either keep the test set as is or apply only clearly invalid-record rules (such as negative duration) and report that choice.

### Response from ChatGPT

Yes, create `trip_duration_min` during integration, but don't remove rows yet unless they are clearly invalid.

Calculate the target directly from the pickup and dropoff timestamps:

```
df["trip_duration_min"] = (    df["tpep_dropoff_datetime"] - df["tpep_pickup_datetime"]).dt.total_seconds() / 60
```

At this stage, I recommend:

- Keep all 400,000 rows initially.
- Identify and flag missing timestamps.
- Identify zero or negative trip durations.
- Identify extreme durations that may indicate data errors.
- Check missing pickup/dropoff location IDs.
- Do not remove rows just because zone names, distances, weather, or holiday names are missing.

After examining the distributions, remove trips with invalid timestamps or durations. Define reasonable duration limits based on your project assumptions and apply the same rules to training and testing.

One important distinction: **do not use&#x20;**`trip_duration_min`**&#x20;as a feature.** It is your target variable.

Also, since 2025 is your test set, avoid using its target distribution to tune cleaning thresholds. Establish your rules using domain knowledge and training data, then apply them unchanged to the test set.

### Chosen response (human judgment)

Both Claude and ChatGPT agreed that we should create trip_duration_min here during integration and hold off on dropping any rows so our baseline model sees the raw data and we can measure the impact of cleaning later. I went with Claude's response because it strictly says not to drop anything yet, while ChatGPT suggested removing invalid rows right away. Claude also gave a reminder to keep tpep_pickup_datetime and tpep_dropoff_datetime for the cleaning step.

### What I changed and why

I did not change anything in my add_target() function since it already computes trip_duration_min = (tpep_dropoff_datetime - tpep_pickup_datetime) / 60 for both integrated_2024 and integrated_2025 while keeping all 400,000 rows and raw timestamp columns intact. Both LLMs also warned not to use the 2025 test set distribution to pick cleaning thresholds later, which we will keep in mind for the next phase.

## Prompt 3:

From this column list:

['VendorID', 'tpep_pickup_datetime', 'tpep_dropoff_datetime', 'passenger_count', 'trip_distance', 'RatecodeID', 'store_and_fwd_flag', 'PULocationID', 'DOLocationID', 'payment_type', 'fare_amount', 'extra', 'mta_tax', 'tip_amount', 'tolls_amount', 'improvement_surcharge', 'total_amount', 'congestion_surcharge', 'Airport_fee', 'trip_id', 'year', 'month', 'pickup_borough', 'pickup_zone', 'pickup_service_zone', 'dropoff_borough', 'dropoff_zone', 'dropoff_service_zone', 'est_distance_km', 'temperature_2m', 'relative_humidity_2m', 'precipitation', 'rain', 'snowfall', 'wind_speed_10m', 'holiday_name', 'is_holiday', 'trip_duration_min']

Which columns must never be used as features because they're only known after the trip?

### Validation

I expect both LLMs to tell me to exclude all post-trip columns that cause data leakage:  tpep_dropoff_datetime, trip_distance, payment_type, fare_amount, extra, mta_tax, tip_amount, tolls_amount, improvement_surcharge, total_amount, congestion_surcharge, and Airport_fee. We will keep them in our saved Parquet files so the cleaning step can use them to spot bad records, while excluding them as features during modeling.

### Response from Claude

Leakage columns, known only once the trip has ended, must be excluded:

tpep_dropoff_datetime, because trip_duration_min is computed directly from it (the target itself is also obviously excluded).

trip_distance, because the taxi meter records the actual distance driven only at trip end. Use est_distance_km (zone-to-zone distance) instead, which is known at pickup.

fare_amount, extra, mta_tax, tip_amount, tolls_amount, improvement_surcharge, total_amount, congestion_surcharge and Airport_fee, because fares are computed from the actual time and distance, and tips and tolls are only known after the ride. fare_amount and total_amount in particular encode duration almost directly.

payment_type, because it is recorded at the end of the trip (and is tied to tip recording).

store_and_fwd_flag is a borderline case: it describes whether the record was held in vehicle memory before upload, so it is not available as a trip attribute at pickup and has no causal link to duration. Drop it.

passenger_count and RatecodeID are driver-entered at the start in principle, but RatecodeID can be set or changed during the trip (for example airport or negotiated fares), so treat it with caution. Many analysts keep it, but it is a judgment call you should state.

Safe at pickup time: VendorID, tpep_pickup_datetime (and derived hour, weekday, month), PULocationID, DOLocationID (the destination is typically known when the trip is booked or hailed, so state that assumption), the zone and borough columns, est_distance_km, the weather columns, holiday_name and is_holiday.

Not features for other reasons: trip_id (identifier), year (constant per split), and holiday_name (use is_holiday instead).

### Response from ChatGPT

The following columns must never be used as features because they are only known during or after the trip:

```
post_trip_columns = [    "tpep_dropoff_datetime",    "trip_distance",    "fare_amount",    "extra",    "mta_tax",    "tip_amount",    "tolls_amount",    "improvement_surcharge",    "total_amount",    "congestion_surcharge",    "Airport_fee",    "trip_duration_min"]
```

A few additional considerations:

- `trip_distance`: measured during the trip, so unavailable at prediction time.
- `tpep_dropoff_datetime`: directly reveals when the trip ends.
- Fare and payment-related columns: depend on the completed trip.
- `trip_duration_min`: this is your target and must never be a feature.

Keep `tpep_pickup_datetime`, pickup location, dropoff location (if known when predicting), weather, and holiday information.

Also exclude `trip_id` because it is an identifier, not a meaningful predictive feature.

The exact feature list ultimately depends on your prediction scenario, particularly whether the dropoff location is known when the prediction is made.

### Chosen response (human judgment)

Both Claude and ChatGPT agreed on the main post-trip leakage columns to exclude: tpep_dropoff_datetime, trip_distance, all fare and fee columns (fare_amount, extra, mta_tax, tip_amount, tolls_amount, improvement_surcharge, total_amount, congestion_surcharge, Airport_fee), and the target trip_duration_min itself. I went with Claude's response because it caught payment_type, pointed out borderline fields like store_and_fwd_flag and RatecodeID, and separated non-feature columns like trip_id, year, and holiday_name.

### What I changed and why

I didn't change the integrated Parquet files since we need to keep all 38 columns saved so the cleaning phase can inspect metered distance and fare anomalies. Based on Claude's breakdown, we will exclude tpep_dropoff_datetime, trip_distance, payment_type, store_and_fwd_flag, all fare/fee columns, trip_id, year, and holiday_name from our modeling features, and note our assumption that DOLocationID (and RatecodeID if used) is known at pickup time.