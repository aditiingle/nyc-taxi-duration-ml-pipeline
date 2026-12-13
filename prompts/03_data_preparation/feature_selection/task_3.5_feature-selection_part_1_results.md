# Task 3.5 — Feature Selection (Part 1) Results

## Target Correlation Table (train 2024, sorted by $|r|$))

| Feature | Correlation ($r$) |
| :--- | ---: |
| `est_distance_km` | 0.781288 |
| `log_est_distance` | 0.763086 |
| `pu_zone_avg_duration` | 0.548970 |
| `is_airport` | 0.543274 |
| `pickup_borough_Manhattan` | -0.494537 |
| `pickup_borough_Queens` | 0.474538 |
| `pickup_service_zone_Yellow Zone` | -0.458350 |
| `do_zone_avg_duration` | 0.455243 |
| `rate_standard` | -0.378687 |
| `dropoff_borough_Manhattan` | -0.376021 |
| `dropoff_service_zone_Yellow Zone` | -0.333507 |
| `dropoff_borough_Queens` | 0.232011 |
| `dropoff_borough_Brooklyn` | 0.231340 |
| `dropoff_service_zone_Boro Zone` | 0.228108 |
| `same_zone` | -0.157648 |
| `pickup_service_zone_Boro Zone` | 0.128981 |
| `pickup_borough_Brooklyn` | 0.117152 |
| `rate_unknown` | 0.103722 |
| `hour_cos` | -0.097956 |
| `dropoff_borough_EWR` | 0.094643 |
| `dropoff_service_zone_EWR` | 0.094643 |
| `rate_newark` | 0.091458 |
| `rate_nassau_westchester` | 0.085616 |
| `dropoff_service_zone_Unknown` | 0.076936 |
| `dropoff_borough_Unknown` | 0.076936 |
| `relative_humidity_2m` | -0.076155 |
| `temperature_2m` | 0.073436 |
| `month_10` | 0.060877 |
| `rate_negotiated` | 0.054490 |
| `is_weekend` | -0.043576 |
| `weekday_sin` | 0.040689 |
| `passenger_count` | 0.040165 |
| `dropoff_borough_Staten Island` | 0.037591 |
| `VendorID_2` | -0.030526 |
| `pickup_weekday` | -0.029329 |
| `hour_sin` | -0.025479 |
| `wind_speed_10m` | 0.020903 |
| `weekday_cos` | -0.016305 |
| `VendorID_6` | 0.015971 |
| `is_holiday` | -0.015803 |
| `is_snowing` | -0.011915 |
| `snowfall` | -0.011738 |
| `pickup_hour` | 0.007851 |
| `month_7` | 0.007553 |
| `rain` | -0.003210 |
| `pickup_service_zone_Unknown` | 0.002403 |
| `pickup_borough_Unknown` | 0.002403 |
| `pickup_borough_Staten Island` | 0.002012 |
| `pickup_borough_EWR` | 0.001818 |
| `pickup_service_zone_EWR` | 0.001818 |
| `is_raining` | -0.001537 |
| `month_4` | 0.000002 |

## `weak` Candidate List (11 features)

```python
weak = [
    'VendorID_6',
    'pickup_borough_EWR',
    'pickup_borough_Staten Island',
    'pickup_service_zone_EWR',
    'pickup_hour',
    'month_7',
    'rain',
    'pickup_service_zone_Unknown',
    'pickup_borough_Unknown',
    'is_raining',
    'month_4'
]
```