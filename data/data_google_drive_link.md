# Google Drive Data Folder

Link: https://drive.google.com/drive/folders/18FpxioVFxF46qNTyy_74fmwVVyhKO7Zc?usp=sharing

All raw data we used in the notebook is in this shared folder.

# Sources on the net we downloaded the data files from:

## Yellow Taxi Trip Records

Train (2024):

January: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
April: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-04.parquet
July: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-07.parquet
October: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-10.parquet

Test (2025):

January: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-01.parquet
April: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-04.parquet
July: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-07.parquet
October: https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2025-10.parquet


## Taxi Zone Shapefile

Source: NYC Taxi and Limousine Commission (TLC), used to compute distances between zones

Download: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip

## Taxi Zone Lookup

Source: NYC Taxi and Limousine Commission (TLC)

Download: https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv

## Hourly Weather

Source: Open-Meteo Historical Weather API, one point for NYC (latitude 40.75, longitude -73.98), hourly, in New York time

Download: https://archive-api.open-meteo.com/v1/archive?latitude=40.75&longitude=-73.98&start_date=2024-01-01&end_date=2024-01-31&hourly=temperature_2m,relative_humidity_2m,precipitation,rain,snowfall,wind_speed_10m&timezone=America%2FNew_York (change start_date and end_date for each month)

## US Holidays

Source: Nager.Date Public Holiday API, United States, saved as raw_data/holidays/holidays_2024.json and holidays_2025.json (only nationwide holidays, global = true, are used)

Download: https://date.nager.at/api/v3/PublicHolidays/2024/US (change 2024 to 2025 for the second year)
