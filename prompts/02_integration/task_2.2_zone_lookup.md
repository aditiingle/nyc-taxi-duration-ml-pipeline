# Task 2.2 – Join the taxi zone lookup (Massimo R)

## Prompt 1: 

I have two taxi trip dataframes, train (2024) and test (2025), with 400,000 rows each. Both contain PULocationID and DOLocationID as int32. My taxi zone lookup has 265 rows and contains LocationID (int64), Borough, Zone and service_zone. Which key and join type should I use, and how can I join the same lookup for both pickup and drop-off locations without overwriting the columns or losing any trips?

### Validation

I think I should use two left joins because I want to keep all the trips in both datasets. I'll join PULocationID and DOLocationID with LocationID and rename the lookup columns using pickup and dropoff prefixes. I'll validate this by checking that both dataframes still have 400,000 rows after the joins and that trip_id is still unique.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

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
