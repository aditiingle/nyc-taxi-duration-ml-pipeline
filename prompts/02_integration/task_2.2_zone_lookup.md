# Task 2.2 – Join the taxi zone lookup (Massimo R)

## Prompt 1: 

I have two taxi trip dataframes, train (2024) and test (2025), with 400,000 rows each. Both contain PULocationID and DOLocationID as int32. My taxi zone lookup has 265 rows and contains LocationID (int64), Borough, Zone and service_zone. Which key and join type should I use, and how can I join the same lookup for both pickup and drop-off locations without overwriting the columns or losing any trips?

### Validation

I think I should use two left joins because I want to keep all the trips in both datasets. I'll join PULocationID and DOLocationID with LocationID and rename the lookup columns using pickup and dropoff prefixes. I'll validate this by checking that both dataframes still have 400,000 rows after the joins and that trip_id is still unique.


### Response from Claude

Key: join trips to the lookup on the location ID (PULocationID and DOLocationID in the trips, LocationID in the lookup). Join type: left join with the trips on the left, so every trip is kept even if an ID has no match.

To avoid overwriting, merge twice with a prefixed copy of the lookup each time, so the pickup and drop-off columns get different names (PU_ and DO_).

The dtypes (int32 vs int64) are fine: pandas merges them without an error. Casting the key columns to the same dtype is optional.

```python
import pandas as pd

def add_zones(df, zones):
    n = len(df)
    pu = zones.add_prefix("PU_").rename(columns={"PU_LocationID": "PULocationID"})
    do = zones.add_prefix("DO_").rename(columns={"DO_LocationID": "DOLocationID"})
    out = df.merge(pu, on="PULocationID", how="left", validate="m:1")
    out = out.merge(do, on="DOLocationID", how="left", validate="m:1")
    assert len(out) == n
    assert out["trip_id"].is_unique
    return out

train = add_zones(train, zones)
test = add_zones(test, zones)

print(train.shape, test.shape)  # expect (400000, 28) each
```

Notes:
- `validate="m:1"` raises an error if the lookup has duplicate LocationIDs, which would otherwise duplicate trips.
- The row count stays at 400,000 and the column count goes from 22 to 28 (3 new columns per side).
- IDs 264 and 265 exist in the lookup as "Unknown" and are kept as they are. Handle them in the cleaning step.
- Merge resets the index, but the trip order is preserved with a left join, so no sorting is needed. Use `trip_id` as the identifier if you need to check alignment later.

### Response from ChatGPT

Use two left joins for each dataset. Match `PULocationID` to `LocationID` for pickup and `DOLocationID` to `LocationID` for drop-off. Both keys are integers, so `int32` and `int64` can join directly. Prefix the lookup columns with `PU_` and `DO_` to keep them distinct.

```python
# zone_lookup is your 265-row lookup DataFrame
pickup = zone_lookup.add_prefix("PU_").rename(columns={"PU_LocationID": "PULocationID"})
dropoff = zone_lookup.add_prefix("DO_").rename(columns={"DO_LocationID": "DOLocationID"})

def add_zones(trips):
    result = trips.merge(pickup, on="PULocationID", how="left", validate="many_to_one")
    result = result.merge(dropoff, on="DOLocationID", how="left", validate="many_to_one")
    assert len(result) == len(trips)
    return result

train = add_zones(train)
test = add_zones(test)
```

Each dataset keeps all 400,000 trips and grows from 22 to 28 columns. Unmatched IDs get missing zone details. `validate="many_to_one"` raises an error if duplicate lookup IDs would multiply trips.

### Chosen response

Both LLMs gave me similar answers. Both say to use 2 left joins, which is what I was expecting. I still prefer Claude's response because the suggested function takes both Dataframes as parameters. It also checks that trip_id remains unique after the joins. Both also suggested to use merge validation to prevent duplicate location IDs from increasing the number of trips. 

### What I changed and why

I will use Claude's generated code. I had to change the variable naming of the PU_ and DO_ prefixes to pickup_ and dropoff_ to follow our team's naming conventions. I lowercased the column names and added a row count check after each join instead of only checking after both joins. This is meant to help that no trips are lost or duplicated when integrating. I will also keep the merge validation and the trip_id uniqueness check suggested by Claude.

---

## Prompt 2:

My taxi zone lookup contains LocationID, Borough, Zone and service_zone. Which functional dependencies should hold in this dataset? Can I join on the zone name instead of the location ID?

Plain text, code in code blocks, short answers.

### Validation

Based on what we learned in Lab 3 about functional dependencies, I think LocationID should determine Borough, Zone and service_zone. I don't think Zone determines LocationID because different locations could have the same zone name. I'll validate this by checking for functional dependency violations in the actual lookup dataset.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 3: 

The taxi zone lookup contains zones 264 (Unknown) and 265 (Outside of NYC), which don't have a real borough. What should I do with trips containing these location IDs during integration?

Plain text, code in code blocks, short answers.

### Validation

I think I should keep these trips because our team is not cleaning the data until after integration and the baseline model should use the raw integrated data. I'll check how many trips contain these IDs without removing or modifying them.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why
