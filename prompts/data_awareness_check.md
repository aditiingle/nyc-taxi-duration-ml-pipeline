# Data-Awareness Check
<br><br><br>



# Prompt 1. What are all the columns that the NYC TLC yellow taxi trip data has for a month?
<br><br>

# Claude:

A monthly yellow taxi file from 2025 or later has **20 columns**. Beginning with the 2025 data, the TLC added a cbd_congestion_fee column to the Yellow, Green and High Volume FHV datasets for the new congestion pricing charges. Files from before 2025 have the first 19 only.

| # | Column | What it holds |
|---|---|---|
| 1 | `VendorID` | Code for the TPEP provider that supplied the record |
| 2 | `tpep_pickup_datetime` | Date and time the meter was started |
| 3 | `tpep_dropoff_datetime` | Date and time the meter was stopped |
| 4 | `passenger_count` | Number of passengers, as entered by the driver |
| 5 | `trip_distance` | Trip distance in miles, from the taximeter |
| 6 | `RatecodeID` | Final rate code (standard, JFK, Newark, negotiated, etc.) |
| 7 | `store_and_fwd_flag` | Y/N: whether the record was stored in the vehicle before it was sent |
| 8 | `PULocationID` | TLC Taxi Zone where the meter was started |
| 9 | `DOLocationID` | TLC Taxi Zone where the meter was stopped |
| 10 | `payment_type` | How the rider paid (credit card, cash, no charge, dispute, etc.) |
| 11 | `fare_amount` | Time-and-distance fare from the meter |
| 12 | `extra` | Other extras and surcharges |
| 13 | `mta_tax` | MTA tax, applied automatically from the metered rate |
| 14 | `tip_amount` | Tip (only credit card tips are recorded; cash tips aren't) |
| 15 | `tolls_amount` | Total tolls paid on the trip |
| 16 | `improvement_surcharge` | Improvement surcharge charged at flag drop |
| 17 | `total_amount` | Total charged to the rider (cash tips not included) |
| 18 | `congestion_surcharge` | NYS congestion surcharge collected on the trip |
| 19 | `airport_fee` | Fee for pickups at LaGuardia and JFK only |
| 20 | `cbd_congestion_fee` | Per-trip charge for the MTA Congestion Relief Zone, starting Jan. 5, 2025 |

Here are a few things that can trip people up:
- **Older years have fewer columns.** `congestion_surcharge` and `airport_fee` were added in later years, so older files don't have them.
- **Letter case can change.** In some monthly Parquet files the column is named `Airport_fee` instead of `airport_fee`. If you're combining several months, it helps to lowercase all the column names first.

You can check the exact schema of the month you're using with this command:

```bash
python -c "import pyarrow.parquet as pq; print(pq.read_schema('yellow_tripdata_2025-01.parquet'))"
```

The official [Yellow Taxi data dictionary (PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf) lists the full set of codes for `VendorID`, `RatecodeID` and `payment_type`.
<br><br>

# ChatGPT:

The **NYC Taxi & Limousine Commission (TLC) Yellow Taxi Trip Records** dataset is published monthly in `.parquet` format, with each row representing an individual taxi trip.

The standard 2025 dataset contains **20 columns**, compared with 19 columns in the 2024 dataset, due to the introduction of a new congestion fee.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://www.nyc.gov\&sz=32)

TLC+1



## **1. Complete list of columns (2025 schema)**

| #  | Column name             | Logical data type | Description                                            |
| -- | ----------------------- | ----------------- | ------------------------------------------------------ |
| 1  | `VendorID`              | Integer           | Trip data provider ID                                  |
| 2  | `tpep_pickup_datetime`  | Timestamp         | Pickup date and time                                   |
| 3  | `tpep_dropoff_datetime` | Timestamp         | Drop-off date and time                                 |
| 4  | `passenger_count`       | Integer           | Number of passengers                                   |
| 5  | `trip_distance`         | Double            | Distance travelled in miles                            |
| 6  | `RatecodeID`            | Integer           | Fare rate category                                     |
| 7  | `store_and_fwd_flag`    | String            | Whether the trip record was stored before transmission |
| 8  | `PULocationID`          | Integer           | Pickup taxi zone ID                                    |
| 9  | `DOLocationID`          | Integer           | Drop-off taxi zone ID                                  |
| 10 | `payment_type`          | Integer           | Payment method code                                    |
| 11 | `fare_amount`           | Double            | Base metered fare                                      |
| 12 | `extra`                 | Double            | Additional charges and surcharges                      |
| 13 | `mta_tax`               | Double            | MTA tax                                                |
| 14 | `tip_amount`            | Double            | Electronically recorded tip                            |
| 15 | `tolls_amount`          | Double            | Total toll charges                                     |
| 16 | `improvement_surcharge` | Double            | Improvement surcharge                                  |
| 17 | `total_amount`          | Double            | Total charge, excluding cash tips                      |
| 18 | `congestion_surcharge`  | Double            | NY State congestion surcharge                          |
| 19 | `Airport_fee`           | Double            | Airport-related fee                                    |
| 20 | `cbd_congestion_fee`    | Double            | Central Business District congestion charge            |

All monetary amounts are in USD.

## **2. Schema changes by year**

| Year      | Columns  | Changes                                |
| --------- | -------- | -------------------------------------- |
| 2019–2020 | 18       | Includes congestion surcharge          |
| 2021–2024 | 19       | Includes airport fee                   |
| 2025      | 20       | Added `cbd_congestion_fee`             |
| 2026      | Up to 21 | New trip request source field reported |

Some 2026 files have an additional field indicating how a ride was requested. Since you haven't specified a month, I've used the documented 2025 schema as the baseline rather than assuming all monthly files have identical schemas.&#x20;

[image](https://www.google.com/s2/favicons?domain=https://docs.transitlab.nyc\&sz=32)

transitlab.nyc docs+1



## **3. Columns you can derive for analytics**

The following columns are not part of the standard raw dataset but can be useful for a data engineering or analytics project.

| Derived column          | Calculation                          |
| ----------------------- | ------------------------------------ |
| `trip_id`               | Generated unique identifier          |
| `trip_duration_minutes` | Drop-off time − pickup time          |
| `pickup_date`           | Date extracted from pickup timestamp |
| `pickup_hour`           | Hour extracted from pickup timestamp |
| `day_of_week`           | Day extracted from pickup timestamp  |
| `is_weekend`            | Saturday or Sunday                   |
| `average_speed_mph`     | Distance / duration in hours         |
| `tip_percentage`        | Tip / fare × 100                     |
| `fare_per_mile`         | Fare / distance                      |
| `pickup_borough`        | Join with taxi zone lookup           |
| `dropoff_borough`       | Join with taxi zone lookup           |
| `pickup_zone`           | Join with taxi zone lookup           |
| `dropoff_zone`          | Join with taxi zone lookup           |

## **4. How to check the exact schema using Python**

You can use PyArrow to inspect a monthly Parquet file without loading all its rows into memory.

```
import pyarrow.parquet as pqfile = "yellow_tripdata_2025-01.parquet"schema = pq.read_schema(file)print("Total columns:", len(schema))for field in schema:    print(field.name, field.type)
```

This is particularly useful when building a data pipeline across multiple years because column names, physical data types and column counts can vary.

## **5. Official dataset download links**

- [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page?utm_source=chatgpt.com)
- [Official Yellow Taxi Data Dictionary (PDF)](https://www.nyc.gov/assets/tlc/downloads/pdf/data_dictionary_trip_records_yellow.pdf?utm_source=chatgpt.com)
- [January 2025 Yellow Taxi Parquet File](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet?utm_source=chatgpt.com)
- [Taxi Zone Lookup CSV](https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv?utm_source=chatgpt.com)

**Important:** The raw dataset does not contain a unique trip ID, driver ID, passenger ID or vehicle ID. If you're designing a database or data warehouse, you'll need to generate your own trip identifier.
<br><br><br>


# Prompt 2: What are all the columns in each of these datasets: NYC TLC taxi zone lookup table, NYC TLC taxi zones shapefile, Open-Meteo hourly weather data for New York City, and Nager.Date US public holidays API?
<br><br>

# Claude:

Here are the columns for each one. The two TLC files have a fixed set of columns. Open-Meteo and Nager.Date are APIs, so their "columns" are the fields in the JSON they send back.

### 1. NYC TLC taxi zone lookup table (`taxi_zone_lookup.csv`), 4 columns

| Column | What it holds |
|---|---|
| `LocationID` | Zone ID, matching `PULocationID` / `DOLocationID` in the trip data |
| `Borough` | Borough name (Manhattan, Brooklyn, Queens, Bronx, Staten Island, EWR, Unknown) |
| `Zone` | Zone or neighborhood name |
| `service_zone` | Service area (Yellow Zone, Boro Zone, Airports, EWR) |

### 2. NYC TLC taxi zones shapefile (`taxi_zones.shp`), 6 attribute fields plus geometry

| Column | What it holds |
|---|---|
| `OBJECTID` | Object ID |
| `Shape_Leng` | Perimeter length of the zone polygon |
| `Shape_Area` | Area of the zone polygon |
| `zone` | Zone name |
| `LocationID` | TLC zone ID, the key for joining to trips and the lookup table |
| `borough` | Borough name |
| `geometry` | Polygon/MultiPolygon (added when you load it with GeoPandas) |

In the shapefile, `zone` and `borough` are lowercase, while the lookup CSV uses `Zone` and `Borough`. Use `LocationID` as the join key.

### 3. Open-Meteo hourly weather for NYC (no fixed list)

Open-Meteo has no fixed schema. The `hourly` parameter takes a list of the weather variables you want returned, either comma-separated or as repeated &hourly= entries in the URL. So the columns are always `time` plus whatever variables you request. This is how the response is laid out: "hourly": { "time": [...], "wind_speed_10m": [...], "temperature_2m": [...].

Common variables for taxi-demand analysis:

| Column | What it holds |
|---|---|
| `time` | Hourly timestamp (always included) |
| `temperature_2m` | Air temperature at 2 m |
| `apparent_temperature` | "Feels like" temperature |
| `relative_humidity_2m` | Relative humidity |
| `precipitation` | Total precipitation (rain + snow) for the hour |
| `rain` | Rain only |
| `snowfall` | Snowfall |
| `weather_code` | WMO weather condition code |
| `cloud_cover` | Cloud cover (%) |
| `wind_speed_10m` | Wind speed at 10 m |

For past months, use the Historical Weather API (`archive-api.open-meteo.com`). Most variables are instantaneous values for the given hour, but some, such as precipitation, are averaged or summed over the hour before. Also set `timezone=America/New_York` so the timestamps line up with the taxi data.

### 4. Nager.Date US public holidays API, 9 fields

Endpoint: `GET https://date.nager.at/api/v3/PublicHolidays/{year}/US`

| Field | What it holds |
|---|---|
| `date` | Holiday date (`YYYY-MM-DD`) |
| `localName` | Name in the local language |
| `name` | English name |
| `countryCode` | ISO country code (`US`) |
| `fixed` | Whether it falls on the same date every year (deprecated) |
| `global` | `true` if nationwide, `false` if only some states observe it |
| `counties` | List of state codes (e.g. `US-NY`) when not nationwide, otherwise `null` |
| `launchYear` | Year the holiday started (deprecated) |
| `types` | Array of types: Public, Bank, School, Authorities, Optional, Observance |

Nager.Date's own docs now list launchYear as a deprecated field and fixed as a deprecated field, so it's best not to depend on them. For NYC, keep only the holidays where `global` is `true` or `counties` includes `US-NY`.

One thing to watch: a third-party PHP package notes that v3 (date.nager.at/api/v3, with local names) ends on 2027-01-31 and says it has moved to v4. If your project will keep calling this API after January, check Nager.Date's site to confirm that date and see whether v4 changes any field names.
<br><br>

# ChatGPT:

### **1. NYC TLC Taxi Zone Lookup Table (4 columns)**

- `LocationID`
- `Borough`
- `Zone`
- `service_zone`

### **2. NYC TLC Taxi Zones Shapefile (7 columns)**

- `OBJECTID`
- `Shape_Leng`
- `Shape_Area`
- `zone`
- `LocationID`
- `borough`
- `geometry`

### **3. Open-Meteo Hourly Historical Weather Data**

Columns depend on the variables requested from the API.

- `time`
- `temperature_2m`
- `relative_humidity_2m`
- `dew_point_2m`
- `apparent_temperature`
- `pressure_msl`
- `surface_pressure`
- `precipitation`
- `rain`
- `snowfall`
- `snow_depth`
- `weather_code`
- `cloud_cover`
- `cloud_cover_low`
- `cloud_cover_mid`
- `cloud_cover_high`
- `wind_speed_10m`
- `wind_speed_100m`
- `wind_direction_10m`
- `wind_direction_100m`
- `wind_gusts_10m`
- `shortwave_radiation`
- `direct_radiation`
- `direct_normal_irradiance`
- `diffuse_radiation`
- `global_tilted_irradiance`
- `sunshine_duration`
- `et0_fao_evapotranspiration`
- `vapour_pressure_deficit`
- `soil_temperature_0_to_7cm`
- `soil_temperature_7_to_28cm`
- `soil_temperature_28_to_100cm`
- `soil_temperature_100_to_255cm`
- `soil_moisture_0_to_7cm`
- `soil_moisture_7_to_28cm`
- `soil_moisture_28_to_100cm`
- `soil_moisture_100_to_255cm`

### **4. Nager.Date US Public Holidays API (9 columns)**

- `date`
- `localName`
- `name`
- `countryCode`
- `fixed`
- `global`
- `counties`
- `launchYear`
- `types`
<br><br><br>


# Prompt 3: Give me the first 5 rows of the NYC TLC yellow taxi trip data for 2024 and 2025.
<br><br>

# Claude:

I can't download the trip files from my workspace because its network access is turned off. I also don't want to make up rows. This short script will print the real first 5 rows on your machine.

Each year is published as 12 monthly files, so the "first 5 rows" of a year come from its January file:

```python
# first_rows.py
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 250)

base = "https://d37ci6vzurychx.cloudfront.net/trip-data"

for year in (2024, 2025):
    url = f"{base}/yellow_tripdata_{year}-01.parquet"
    df = pd.read_parquet(url)
    print(f"\n=== {year} (January file) — {len(df.columns)} columns ===")
    print(df.head(5))
```

Run it with:

```bash
pip install pandas pyarrow
python first_rows.py
```

If you have DuckDB installed, this is a faster option because it only reads the rows it needs instead of downloading each file (~50 MB):

```bash
duckdb -c "SELECT * FROM 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet' LIMIT 5;"
duckdb -c "SELECT * FROM 'https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet' LIMIT 5;"
```

When you compare the two outputs, you should see:
- **19 columns for 2024 and 20 for 2025.** `cbd_congestion_fee` appears only in 2025.
- **The airport fee column may be named differently.** One year may have `Airport_fee` and the other `airport_fee`, so lowercase the column names before you combine them.
- **The first rows may not be in time order.** Some can even have timestamps from a different month or year. That's a known data-quality issue, so filter on `tpep_pickup_datetime` when you need a clean time range.

If you paste the output here, I can help you look through it.
<br><br>

# ChatGPT:

### **January 2024 — First 5 rows (19 columns)**

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Datasets at Hugging Face

| Column                | Row 1               | Row 2               | Row 3               | Row 4               | Row 5               |
| --------------------- | ------------------- | ------------------- | ------------------- | ------------------- | ------------------- |
| VendorID              | 2                   | 1                   | 1                   | 1                   | 1                   |
| tpep_pickup_datetime  | 2024-01-01 00:57:55 | 2024-01-01 00:03:00 | 2024-01-01 00:17:06 | 2024-01-01 00:36:38 | 2024-01-01 00:46:51 |
| tpep_dropoff_datetime | 2024-01-01 01:17:43 | 2024-01-01 00:09:36 | 2024-01-01 00:35:01 | 2024-01-01 00:44:56 | 2024-01-01 00:52:57 |
| passenger_count       | 1                   | 1                   | 1                   | 1                   | 1                   |
| trip_distance         | 1.72                | 1.80                | 4.70                | 1.40                | 0.80                |
| RatecodeID            | 1                   | 1                   | 1                   | 1                   | 1                   |
| store_and_fwd_flag    | N                   | N                   | N                   | N                   | N                   |
| PULocationID          | 186                 | 140                 | 236                 | 79                  | 211                 |
| DOLocationID          | 79                  | 236                 | 79                  | 211                 | 148                 |
| payment_type          | 2                   | 1                   | 1                   | 1                   | 1                   |
| fare_amount           | 17.70               | 10.00               | 23.30               | 10.00               | 7.90                |
| extra                 | 1.00                | 3.50                | 3.50                | 3.50                | 3.50                |
| mta_tax               | 0.50                | 0.50                | 0.50                | 0.50                | 0.50                |
| tip_amount            | 0.00                | 3.75                | 3.00                | 2.00                | 3.20                |
| tolls_amount          | 0.00                | 0.00                | 0.00                | 0.00                | 0.00                |
| improvement_surcharge | 1.00                | 1.00                | 1.00                | 1.00                | 1.00                |
| total_amount          | 22.70               | 18.75               | 31.30               | 17.00               | 16.10               |
| congestion_surcharge  | 2.50                | 2.50                | 2.50                | 2.50                | 2.50                |
| Airport_fee           | 0.00                | 0.00                | 0.00                | 0.00                | 0.00                |

### **January 2025 — First 5 rows (20 columns)**

[image](https://www.google.com/s2/favicons?domain=https://carpentries-incubator.github.io\&sz=32)

carpentries-incubator.github.io

| Column                 | Row 1               | Row 2               | Row 3               | Row 4               | Row 5               |
| ---------------------- | ------------------- | ------------------- | ------------------- | ------------------- | ------------------- |
| VendorID               | 1                   | 1                   | 1                   | 2                   | 2                   |
| tpep_pickup_datetime   | 2025-01-01 00:18:38 | 2025-01-01 00:32:40 | 2025-01-01 00:44:04 | 2025-01-01 00:14:27 | 2025-01-01 00:21:34 |
| tpep_dropoff_datetime  | 2025-01-01 00:26:59 | 2025-01-01 00:35:13 | 2025-01-01 00:46:01 | 2025-01-01 00:20:01 | 2025-01-01 00:25:06 |
| passenger_count        | 1                   | 1                   | 1                   | 3                   | 3                   |
| trip_distance          | 1.60                | 0.50                | 0.60                | 0.52                | 0.66                |
| RatecodeID             | 1                   | 1                   | 1                   | 1                   | 1                   |
| store_and_fwd_flag     | N                   | N                   | N                   | N                   | N                   |
| PULocationID           | 229                 | 236                 | 141                 | 244                 | 244                 |
| DOLocationID           | 237                 | 237                 | 141                 | 244                 | 116                 |
| payment_type           | 1                   | 1                   | 1                   | 2                   | 2                   |
| fare_amount            | 10.00               | 5.10                | 5.10                | 7.20                | 5.80                |
| extra                  | 3.50                | 3.50                | 3.50                | 1.00                | 1.00                |
| mta_tax                | 0.50                | 0.50                | 0.50                | 0.50                | 0.50                |
| tip_amount             | 3.00                | 2.02                | 2.00                | 0.00                | 0.00                |
| tolls_amount           | 0.00                | 0.00                | 0.00                | 0.00                | 0.00                |
| improvement_surcharge  | 1.00                | 1.00                | 1.00                | 1.00                | 1.00                |
| total_amount           | 18.00               | 12.12               | 12.10               | 9.70                | 8.30                |
| congestion_surcharge   | 2.50                | 2.50                | 2.50                | 0.00                | 0.00                |
| Airport_fee            | 0.00                | 0.00                | 0.00                | 0.00                | 0.00                |
| **cbd_congestion_fee** | 0.00                | 0.00                | 0.00                | 0.00                | 0.00                |

Both tables use January data and are transposed for readability. The values come from published dataset previews rather than directly executing the original Parquet files.

**Original files:** [January 2024](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet?utm_source=chatgpt.com) | [January 2025](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet?utm_source=chatgpt.com)