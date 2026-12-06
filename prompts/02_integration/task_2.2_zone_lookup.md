# Task 2.2 – Join the taxi zone lookup (Massimo R)

## Prompt 1: Decide

Here are the trips and zone lookup schemas [paste dtypes and 3 rows of each]. Which key and join type should we use, and how do we join the same lookup for both pickup and drop-off without the columns overwriting each other?

Plain text, code in code blocks, short answers.

### Validation

Expected answer before asking: Use LocationID as the lookup key and perform two left joins using PULocationID and DOLocationID. Use pickup_ and dropoff_ prefixes to avoid overlapping column names. Preserve all rows.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 2: Confirm

Which functional dependencies should hold in the zone lookup? Can we join on the zone name instead of the ID?

Plain text, code in code blocks, short answers.

### Validation

Expected answer before asking: LocationID determines Borough, Zone and service_zone. Zone names may repeat, so Zone does not uniquely determine LocationID. Validate using Lab 3 and the actual zone lookup data.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

---

## Prompt 3: Decide

Zones 264 (Unknown) and 265 (Outside of NYC) have no real borough. What should we do with them at integration time?

Plain text, code in code blocks, short answers.

### Validation

Expected answer before asking: Keep all trips and their original lookup labels. Do not clean or remove rows during integration.

Actual validation: Pending.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why
