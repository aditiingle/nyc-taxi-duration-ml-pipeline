# Task 3.6 — Feature Selection (Part 2) Results

## Redundant Pairs (train 2024, $|r| > 0.9$)

| Feature kept | Candidate | $\|r\|$ |
| :--- | :--- | ---: |
| `est_distance_km` | `log_est_distance` | 0.910 |
| `pu_zone_avg_duration` | `pickup_borough_Manhattan` | 0.901 |
| `pickup_borough_EWR` | `pickup_service_zone_EWR` | 1.000 |
| `pickup_borough_Manhattan` | `pickup_borough_Queens` | 0.905 |
| `pickup_borough_Manhattan` | `pickup_service_zone_Yellow Zone` | 0.911 |
| `pickup_borough_Unknown` | `pickup_service_zone_Unknown` | 1.000 |
| `dropoff_borough_EWR` | `dropoff_service_zone_EWR` | 1.000 |
| `dropoff_borough_Unknown` | `dropoff_service_zone_Unknown` | 1.000 |

## Drop-One Table (2024 validation split, 80/20, random_state=42)

Base validation RMSE with all 52 features: 7.2859

`to_check` (22 columns) = Task 3.5's 11 weak features + 6 redundant-pair candidates + the 5 `rate_*` columns.

| Column | RMSE | Change |
| :--- | ---: | ---: |
| `rate_negotiated` | 7.285789 | -0.000066 |
| `pickup_borough_EWR` | 7.285854 | 0.000000 |
| `pickup_service_zone_Unknown` | 7.285854 | 0.000000 |
| `pickup_service_zone_EWR` | 7.285854 | 0.000000 |
| `dropoff_service_zone_EWR` | 7.285854 | 0.000000 |
| `pickup_borough_Unknown` | 7.285854 | 0.000000 |
| `dropoff_service_zone_Unknown` | 7.285854 | 0.000000 |
| `rain` | 7.285887 | 0.000033 |
| `rate_standard` | 7.286100 | 0.000246 |
| `pickup_borough_Staten Island` | 7.286242 | 0.000388 |
| `pickup_hour` | 7.286305 | 0.000450 |
| `rate_unknown` | 7.286477 | 0.000623 |
| `VendorID_6` | 7.286914 | 0.001060 |
| `month_7` | 7.287519 | 0.001665 |
| `rate_newark` | 7.287669 | 0.001815 |
| `is_raining` | 7.288047 | 0.002193 |
| `pickup_borough_Manhattan` | 7.288952 | 0.003098 |
| `month_4` | 7.291357 | 0.005502 |
| `pickup_borough_Queens` | 7.292493 | 0.006639 |
| `pickup_service_zone_Yellow Zone` | 7.293396 | 0.007542 |
| `rate_nassau_westchester` | 7.297715 | 0.011861 |
| `log_est_distance` | 7.462317 | 0.176463 |

Rule: change ≤ 0 (with a 1e-9 tolerance for rounding): drop; above 0: keep. From each identical pair, the borough column is kept so the information isn't lost.

## Dropped (5 features)

```python
dropped = [
    'rate_negotiated',
    'pickup_service_zone_Unknown',
    'pickup_service_zone_EWR',
    'dropoff_service_zone_EWR',
    'dropoff_service_zone_Unknown'
]
```

Validation RMSE with the final 47 features: 7.2858 (change -0.000066 from all 52 features).

## Final `features` List (47 features)

```python
features = [
    'passenger_count',
    'est_distance_km',
    'temperature_2m',
    'relative_humidity_2m',
    'rain',
    'snowfall',
    'wind_speed_10m',
    'is_holiday',
    'pickup_hour',
    'pickup_weekday',
    'is_weekend',
    'hour_sin',
    'hour_cos',
    'weekday_sin',
    'weekday_cos',
    'log_est_distance',
    'same_zone',
    'is_airport',
    'pu_zone_avg_duration',
    'do_zone_avg_duration',
    'VendorID_2',
    'VendorID_6',
    'month_4',
    'month_7',
    'month_10',
    'rate_nassau_westchester',
    'rate_newark',
    'rate_standard',
    'rate_unknown',
    'is_raining',
    'is_snowing',
    'pickup_borough_Brooklyn',
    'pickup_borough_EWR',
    'pickup_borough_Manhattan',
    'pickup_borough_Queens',
    'pickup_borough_Staten Island',
    'pickup_borough_Unknown',
    'pickup_service_zone_Boro Zone',
    'pickup_service_zone_Yellow Zone',
    'dropoff_borough_Brooklyn',
    'dropoff_borough_EWR',
    'dropoff_borough_Manhattan',
    'dropoff_borough_Queens',
    'dropoff_borough_Staten Island',
    'dropoff_borough_Unknown',
    'dropoff_service_zone_Boro Zone',
    'dropoff_service_zone_Yellow Zone'
]
```

## Final Tables

| Table | Shape |
| :--- | ---: |
| `X_train` | (385199, 47) |
| `y_train` | (385199,) |
| `X_test` | (363161, 47) |
| `y_test` | (363161,) |

Same columns in `X_train` and `X_test`, no missing values. Target: `trip_duration_min`.
