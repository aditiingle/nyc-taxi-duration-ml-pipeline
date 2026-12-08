# Task 3.1 – Cleaning Part 1
By: Massimo R

## Prompt 1: Duplicates

My train and test taxi trip dataframes each contain 400,000 rows and 38 columns. Each trip has a unique trip_id. How should I identify and remove duplicate trip records if every trip_id is different?

Plain text, code in code blocks, short answers.

### Validation

I think I should use drop_duplicates() while excluding trip_id from the duplicate check because this attribute is unique for every record. I'll check this using Lab 5 and compare the row counts before and after removing duplicates.


### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 2: Wrong dates

My taxi datasets contain tpep_pickup_datetime, year and month columns. The year and month columns represent the original monthly file each trip came from. How should I identify and remove trips whose pickup date does not match the original file's month or year?

Plain text, code in code blocks, short answers.

### Validation

I think I should use .dt.month and .dt.year to compare the pickup date with the month and year columns. I'll keep only the records where both values match and validate this using Lab 5 and the row counts.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 3: Impossible durations

I'm predicting NYC taxi trip duration in minutes. My training dataset has a minimum duration of -27.3 minutes and a maximum of 1966.83 minutes. My testing dataset has a minimum of -0.75 minutes and a maximum of 7145.3 minutes. How should I handle unrealistic trip durations, and what minimum and maximum duration thresholds would you recommend?

Plain text, code in code blocks, short answers.

### Validation

I think I should remove trips with a duration under 1 minute or over 240 minutes because these are likely invalid or unrealistic taxi trips. I'll validate this using Lab 5, the row counts and the minimum and maximum durations after cleaning.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 4: Negative charges

My taxi trip datasets contain fare_amount and total_amount columns. What should I do with trips that have negative values in either of these columns when cleaning the data for trip duration prediction?

Plain text, code in code blocks, short answers.

### Validation

I think I should remove trips where fare_amount or total_amount is negative because these records could represent refunds or reversed transactions. I'll compare the row counts before and after cleaning and verify that no negative values remain in either column.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Cleaning summary

| Cleaning step | Train rows remaining | Test rows remaining | Train rows removed | Test rows removed |
| --- | --- | --- | --- | --- |
| Before cleaning | 400000 | 400000 | 0 | 0 |
| Duplicates | Pending | Pending | Pending | Pending |
| Wrong dates | Pending | Pending | Pending | Pending |
| Impossible durations | Pending | Pending | Pending | Pending |
| Negative charges | Pending | Pending | Pending | Pending |

## Slide note

Pending.
