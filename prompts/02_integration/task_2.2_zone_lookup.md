# Task 2.2 – Join the taxi zone lookup (Massimo R)

## Prompt 1: 

I have two taxi trip dataframes, train (2024) and test (2025), with 400,000 rows each. Both contain PULocationID and DOLocationID as int32. My taxi zone lookup has 265 rows and contains LocationID (int64), Borough, Zone and service_zone. Which key and join type should I use, and how can I join the same lookup for both pickup and drop-off locations without overwriting the columns or losing any trips?

### Validation

Both train and test started with 400,000 rows and 22 columns. After the pickup join, both had 400,000 rows and 25 columns. After the dropoff join, both had 400,000 rows and 28 columns. The trip_id uniqueness check passed for both datasets, and there were 0 unmatched pickup and dropoff location IDs. No trips were lost or duplicated during integration.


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

### Chosen response (human judgment)

Both LLMs gave me similar answers. Both say to use 2 left joins, which is what I was expecting. I still prefer Claude's response because the suggested function takes both Dataframes as parameters. It also checks that trip_id remains unique after the joins. Both also suggested to use merge validation to prevent duplicate location IDs from increasing the number of trips. 

### What I changed and why

I used Claude's generated code. I had to change the variable naming of the PU_ and DO_ prefixes to pickup_ and dropoff_ to follow our team's naming conventions. I lowercased the column names and added a row count check after each join instead of only checking after both joins. This is meant to help that no trips are lost or duplicated when integrating. I will also keep the merge validation and the trip_id uniqueness check suggested by Claude.

---

## Prompt 2:

My taxi zone lookup contains LocationID, Borough, Zone and service_zone. Which functional dependencies should hold in this dataset? Can I join on the zone name instead of the location ID?

Plain text, code in code blocks, short answers.

### Validation

Using the check_fd() function based on Lab 3, I found that LocationID is unique across all 265 lookup records. LocationID determines Borough, Zone and service_zone with 0 violations each. Zone does not determine LocationID because there are 2 violating groups: Corona (IDs 56 and 57) and Governor's Island/Ellis Island/Liberty Island (IDs 103, 104 and 105). This confirms that LocationID is the correct join key and validates both LLMs' responses.


### Response from Claude

Functional dependencies that should hold:

- LocationID → Borough, Zone, service_zone. LocationID is the primary key, so it determines every other column.
- Zone → Borough is expected to hold in principle, but not guaranteed (see below).
- Borough → service_zone does not hold. For example, Manhattan has both "Yellow Zone" and "Boro Zone" zones, and Queens has "Boro Zone" plus "Airports".
- Zone → LocationID does not hold reliably, so Zone is not a key.

Can you join on zone name? No. Reasons:
- The trip data only contains PULocationID and DOLocationID, so there is no zone name in the trips to join on.
- Zone names are not unique. For example, "Governor's Island/Ellis Island/Liberty Island" appears under several LocationIDs (103, 104, 105), and "Corona" appears under two IDs (56, 57). A join on name would duplicate trips.
- Names are free text and can differ in spelling or spacing, so matches can fail.
- IDs 264 and 265 both have names that are "Unknown" or missing (Zone can be NaN for 264/265), which makes name matching ambiguous.

Check the dependencies in your file:

```python
# LocationID must be unique (key)
print(zones["LocationID"].is_unique)

# Zone -> LocationID: which zone names are duplicated?
dup = zones[zones.duplicated("Zone", keep=False)].sort_values("Zone")
print(dup)

# Borough -> service_zone: should be False (many service zones per borough)
print(zones.groupby("Borough")["service_zone"].nunique())

# Zone -> Borough: any zone name mapping to more than one borough?
print((zones.groupby("Zone")["Borough"].nunique() > 1).any())
```

Use LocationID as the join key. It is the only column that uniquely identifies a row.

### Response from ChatGPT

`LocationID → Borough, Zone, service_zone` should hold. Each location ID is the lookup’s primary key and should appear exactly once.

Use the location ID for both joins. Zone names can repeat across IDs, so `Zone → LocationID` is not guaranteed. Joining on a repeated name could duplicate trips. Match `PULocationID` and `DOLocationID` separately to `LocationID` using left joins.

### Chosen response (human judgment)

Both LLMs agree that LocationID should determine Borough, Zone, and service_zone and that joining on zone names could duplicate trips. I liked Claude's response more because it gave me examples of repeated zone names and provided some test code to check the functional dependencies in the actual dataset

### What I changed and why

The code Claude gave checked each functional dependency separately. I made a function which is similar to what we did in Lab 3. This function can then be reused throughout our group project by everyone. 

---

## Prompt 3: 

The taxi zone lookup contains zones 264 (Unknown) and 265 (Outside of NYC), which don't have a real borough. What should I do with trips containing these location IDs during integration?

Plain text, code in code blocks, short answers.

### Validation

I found 4,290 trips (1.07%) in the training dataset and 3,120 trips (0.78%) in the testing dataset containing location IDs 264 or 265. Both IDs exist in the lookup, so their missing values are not caused by failed joins. Zone 264 has Unknown as its borough, while zone 265 has Outside of NYC as its zone name. I kept all these trips and their original lookup values because cleaning will be done later.
### Response from Claude

Keep them. Integration only adds columns, and dropping or imputing rows belongs to the cleaning step. The left join already keeps these trips, as long as the lookup contains rows for 264 and 265.

One catch: in the TLC file, the "N/A" strings in Borough, Zone and service_zone are read by `pd.read_csv` as NaN by default. To keep them as visible labels instead of hidden missing values, read the lookup like this:

```python
zones = pd.read_csv("taxi_zone_lookup.csv", keep_default_na=False)
```

Then check how many trips are affected, without changing anything:

```python
for name, df in [("train", train), ("test", test)]:
    for side in ["PU", "DO"]:
        n = df[f"{side}LocationID"].isin([264, 265]).sum()
        print(name, side, n, f"{n/len(df):.2%}")

# IDs in trips that are missing from the lookup (should be 0 matches lost)
print(train.filter(like="_Borough").isna().sum())
print(train.loc[train["PULocationID"].isin([264, 265]),
                ["PULocationID", "PU_Borough", "PU_Zone", "PU_service_zone"]].drop_duplicates())
```

Notes:
- Leave the values as they come from the lookup. Do not replace them with a guessed borough.
- Later steps will have a problem with these IDs. Zone-to-zone distance has no real zone centroid for 264 and 265, so those trips will get a missing distance. Decide how to handle them in the cleaning step (drop, impute, or flag).
- Do the same for train and test, and note the share of such trips per year, since a shift between 2024 and 2025 would matter later.


### Response from ChatGPT

Keep every trip with pickup or drop-off ID 264 or 265. Use the same left joins and preserve the original IDs so you can distinguish “Unknown” from “Outside of NYC.”

Keep the borough value exactly as supplied in the lookup, including a missing value or placeholder. Both IDs exist in the lookup, so a missing borough for either one does not indicate a failed join.

### Chosen response (human judgment)

Both LLMs agreed that I should keep all trips containing location IDs 264 and 265. This is because cleaning comes after integration. I am going with ChatGPT's response because it recommends preserving the original lookup values and explains that a missing borough does not necessarily mean the join failed. 

### What I changed and why

I did not follow Claude's recommendation of changing how missing values are read from the lookup because I wanted to preserve the RAW dat. I however used its suggestion on how to count how many trips contain IDs 264 and 265 in both the train and test set. Instead of checking for missing borough values to find failed joins, I checked whether the pickup and dropoff location IDs existed in the lookup directly.
