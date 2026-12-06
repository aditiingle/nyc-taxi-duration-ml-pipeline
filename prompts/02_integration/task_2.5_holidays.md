# Task 2.5 — Add the holiday flag
By: Océane Rakotomalala
 
## Prompt 1:
 
We have the Nager.Date public holiday data for the US for 2024 and 2025, saved as JSON. Each record has date, name, global (True for nationwide holidays) and counties (the states that observe it when global is False, for example US-NY). We want to add an is_holiday flag to each trip by pickup date, for January, April, July and October only. Should we flag only nationwide holidays, or also the state holidays that apply to New York? What are the trade-offs for predicting trip duration?
 
### Validation
 
I think the LLMs will tell me to keep only nationwide holidays (global = true) because it's simple and stays consistent across 2024 and 2025. I'll validate the responses based on this.
 
### Response from Claude
 
I'd include the New York state holidays too, meaning global is True or "US-NY" is in counties. For your four months the choice only changes a day or two per year, though.
 
Within January, April, July and October, the nationwide holidays are New Year's Day, MLK Day and Independence Day. The non-global ones that could apply to New York in those months are mainly Columbus Day in October and possibly Good Friday in April. Check your JSON to see which of these actually list US-NY.
 
If you flag only nationwide holidays, the rule is simple and the same in every year, and those days have a clear effect on traffic: commuting drops, roads are emptier and trips are faster. The downside is that a day like Columbus Day gets labelled as a normal weekday even though NYC behaves differently. Schools and banks are closed, and the Fifth Avenue parade causes congestion in Midtown. The model then treats those trips as ordinary weekday trips.
 
Including the NY holidays describes the city you're actually modelling more accurately. The trade-off is that a partial holiday doesn't always speed traffic up. Columbus Day can slow some trips because of the parade. So the flag mixes days with lighter traffic and days with local congestion, which can weaken its signal. You could keep two flags, is_federal_holiday and is_ny_holiday, and let the models sort it out.
 
Either way the flag will be rare. With about 4 to 6 holiday days out of roughly 123 days a year, fewer than 5% of trips get a 1, so expect a small effect on RMSE. Day of week and hour will matter much more. For KNN, a binary flag counts equally with the other scaled features in the distance, so look at whether it helps or hurts there specifically.
 
```python
import json
import pandas as pd
 
def load_holidays(path, months=(1, 4, 7, 10)):
    with open(path) as f:
        records = json.load(f)
    dates = set()
    for r in records:
        d = pd.to_datetime(r["date"]).date()
        if d.month in months and (r["global"] or "US-NY" in (r.get("counties") or [])):
            dates.add(d)
    return dates
 
holidays = load_holidays("holidays_2024.json") | load_holidays("holidays_2025.json")
df["is_holiday"] = df["tpep_pickup_datetime"].dt.date.isin(holidays).astype(int)
```
 
### Response from ChatGPT
 
You should include both nationwide holidays (`global = True`) and New York State holidays (`counties` contains `US-NY`).
 
Since your dataset contains NYC yellow taxi trips, New York-specific holidays can affect traffic, commuting patterns, business activity, and taxi demand just as nationwide holidays can.
 
The trade-offs are:
 
* Nationwide holidays only: Simpler implementation and fewer flagged dates, but you may miss New York-specific effects.
* Nationwide + New York holidays: More relevant features for NYC trips and potentially better RMSE, but some state holidays may have weaker effects on NYC traffic.
* All US state holidays: Not recommended because holidays in other states are unlikely to directly affect NYC taxi trips and would introduce irrelevant information.
 
I recommend defining `is_holiday = 1` when either `global = True` or `counties` contains `US-NY`.
 
You could implement it as:
 
```
is_holiday = (    holiday["global"] or    "US-NY" in (holiday["counties"] or []))
```
 
One important consideration: holidays can affect trip duration differently depending on the day and time. For example, reduced commuter traffic might shorten trips, while increased tourism might cause congestion in certain areas.
 
For your experiment, compare the RMSE with and without the holiday feature. This will tell you whether it provides useful predictive information rather than assuming that more features automatically improve performance.
 
### Chosen response
 
Both ChatGPT and Claude recommended flagging nationwide holidays plus New York state holidays (global = True or US-NY in counties). I kept my expected answer, nationwide only. When I checked our JSON, Columbus Day is already listed as global, and the only other candidate in our months, Good Friday 2025, doesn't list US-NY. Both rules give the same 8 dates, so the simpler one wins. ChatGPT's idea of comparing RMSE with and without the flag is useful for the modeling step.
 
### What I changed and why
 
Nothing changed in the rule. The check showed the same date appears up to three times (Columbus Day as global, Columbus Day for NY, and Indigenous Peoples' Day on 2024-10-14 and 2025-10-13), so the function has to dedupe by date before joining. I didn't use either LLM's code here, since the functions come from Prompt 3.
 
 
## Prompt 2:
 
Which nationwide US public holidays fall in January, April, July and October of 2024 and 2025? Give the exact dates.
 
### Validation
 
I think the answer is New Year's Day and Martin Luther King Jr. Day in January, none in April, Independence Day in July and Columbus Day in October. I'll check both lists against what the Nager.Date API returns.
 
### Response from Claude
 
Three nationwide holidays fall in your months each year, which makes six days in total. April has none.
 
```
2024-01-01  New Year's Day          Monday
2024-01-15  Martin Luther King Day  Monday
2024-07-04  Independence Day        Thursday
2025-01-01  New Year's Day          Wednesday
2025-01-20  Martin Luther King Day  Monday
2025-07-04  Independence Day        Friday
```
 
Nager.Date marks Columbus Day (2024-10-14 and 2025-10-13) as global False even though it's a federal holiday. So it only gets flagged if you include state holidays and its counties list contains US-NY. Good Friday 2024 was March 29, so in your 2024 data it can't fall in April. Good Friday 2025 was April 18, so it can only appear in the 2025 test year. That creates a mismatch, because the model never sees that holiday during training.
 
One more thing: January 9, 2025 was a national day of mourning for Jimmy Carter, and federal offices closed. I doubt it's in the Nager data, so you probably don't need to handle it, but it could explain an unusual day in your January 2025 data.
 
### Response from ChatGPT
 
According to the U.S. Office of Personnel Management (OPM), the nationwide federal holidays falling in your selected months are:
 
| Month   | 2024                                | 2025                                |
| ------- | ----------------------------------- | ----------------------------------- |
| January | Jan 1 – New Year's Day              | Jan 1 – New Year's Day              |
| January | Jan 15 – Martin Luther King Jr. Day | Jan 20 – Martin Luther King Jr. Day |
| April   | None                                | None                                |
| July    | July 4 – Independence Day           | July 4 – Independence Day           |
| October | Oct 14 – Columbus Day               | Oct 13 – Columbus Day               |
 
Source: [U.S. Office of Personnel Management – Federal Holidays](https://www.opm.gov/policy-data-oversight/pay-leave/federal-holidays/)
 
Note: These are the actual holiday dates, not substitute weekdays observed by federal employees. Inauguration Day on January 20, 2025, is not nationwide; it applies only to eligible federal employees in the Washington, DC area.
 
For your dataset, these are the dates to flag as nationwide holidays.
 
### Chosen response
 
ChatGPT's list matched our JSON exactly: Jan 1, MLK Day, Jul 4 and Columbus Day in both years, 8 dates in total. Claude listed only 6 dates, because it said Nager.Date marks Columbus Day as global False. Our JSON has Columbus Day as both a global entry and a NY entry, so Claude was wrong about the data.
 
### What I changed and why
 
Nothing changed. I'm keeping Claude's note that January 9, 2025 (national day of mourning for Jimmy Carter) isn't in the data, in case January 2025 shows an unusual day. It isn't flagged as a holiday.
 
 
## Prompt 3:
 
My trips are in two dataframes, train_weather (2024) and test_weather (2025), 400,000 rows each, with trip_id, year, month and the raw TLC columns, including tpep_pickup_datetime as datetime64. Write two pandas functions in the same style as this one from our notebook: [paste the add_weather function]. load_holidays(years) reads the files DATA_PATH + f"holidays/holidays_{year}.json", which are saved responses from the Nager.Date API (https://date.nager.at/api/v3/PublicHolidays/{year}/US). Here are the first 2 records: [paste output]. It keeps only nationwide holidays (global = true) and returns one row per date, combining names if two holidays share a date. add_holidays(trips, holidays) left joins on the pickup date with validate="m:1", adds is_holiday as 0/1 with 0 for non-holidays, never edits its input, prints the shape before and after, and asserts the row count is unchanged and trip_id is still unique. Give each function a one-line docstring.
 
### Validation
 
I think I'll get pd.read_json for each year's file, a filter on global == True, pd.to_datetime on the date and a groupby to remove duplicate dates. Then a merge on tpep_pickup_datetime.dt.normalize() with how="left" and validate="m:1", and is_holiday filled with 0, like add_weather does with pickup_hour.
 
### Response from Claude
 
```python
import json
import pandas as pd
 
def load_holidays(years):
    """Load nationwide US holidays for the given years as one row per date."""
    records = []
    for year in years:
        with open(DATA_PATH + f"holidays/holidays_{year}.json") as f:
            records.extend(json.load(f))
    holidays = pd.DataFrame(records)
    holidays = holidays[holidays["global"] == True]
    holidays = holidays.assign(pickup_date=pd.to_datetime(holidays["date"]))
    holidays = (holidays.groupby("pickup_date")["name"]
                .agg(lambda names: "; ".join(sorted(set(names))))
                .rename("holiday_name")
                .reset_index())
    assert holidays["pickup_date"].is_unique
    return holidays
 
def add_holidays(trips, holidays):
    """Add a 0/1 is_holiday flag for the pickup date to each trip without losing trips."""
    print("Before holiday join:", trips.shape)
    out = trips.assign(pickup_date=trips["tpep_pickup_datetime"].dt.normalize())
    out = out.merge(holidays, on="pickup_date", how="left", validate="m:1")
    out = out.assign(is_holiday=out["holiday_name"].notna().astype(int))
    out = out.drop(columns="pickup_date")
    assert len(out) == len(trips)
    assert out["trip_id"].is_unique
    print("After holiday join:", out.shape)
    return out
 
holidays = load_holidays([2024, 2025])
train_holidays = add_holidays(train_weather, holidays)
test_holidays = add_holidays(test_weather, holidays)
```
 
Both sides of the join use midnight datetime64 values. On the trips side, dt.normalize() keeps the column as datetime64, and on the holiday side, pd.to_datetime turns the date strings into the same type. If you used .dt.date on one side instead, the column would become Python date objects and the join would never match.
 
The holiday_name column stays in the output (NaN on non-holiday dates) so you can check which trips got flagged. Drop it before training, because the models only need is_holiday.
 
To check the result, print train_holidays.loc[train_holidays["is_holiday"] == 1, "tpep_pickup_datetime"].dt.date.unique(). For 2024 you should see the three dates from before, plus any stray pickups whose timestamp falls on one of those dates in another month.
 
### Response from ChatGPT
 
```python
import json
import pandas as pd
 
 
def load_holidays(years):
    """Load nationwide US public holidays and combine names for shared dates."""
    holidays = []
 
    for year in years:
        path = DATA_PATH + f"holidays/holidays_{year}.json"
 
        with open(path, "r") as f:
            records = json.load(f)
 
        for record in records:
            if record["global"]:
                holidays.append({
                    "pickup_date": pd.to_datetime(record["date"]),
                    "holiday_name": record["name"]
                })
 
    holidays = pd.DataFrame(holidays)
 
    holidays = (
        holidays.groupby("pickup_date", as_index=False)
        .agg(holiday_name=("holiday_name", lambda x: ", ".join(x)))
    )
 
    return holidays
 
 
def add_holidays(trips, holidays):
    """Add a nationwide holiday flag based on the pickup date without losing trips."""
    print("Before holiday join:", trips.shape)
 
    out = trips.assign(
        pickup_date=trips["tpep_pickup_datetime"].dt.normalize()
    )
 
    out = out.merge(
        holidays.assign(is_holiday=1),
        on="pickup_date",
        how="left",
        validate="m:1"
    )
 
    out["is_holiday"] = out["is_holiday"].fillna(0).astype("int8")
 
    out = out.drop(columns="pickup_date")
 
    assert len(out) == len(trips)
    assert out["trip_id"].is_unique
 
    print("After holiday join:", out.shape)
 
    return out
```
 
Usage:
 
```python
holidays = load_holidays([2024, 2025])
 
train_weather = add_holidays(train_weather, holidays)
test_weather = add_holidays(test_weather, holidays)
```
 
`dt.normalize()` sets the pickup timestamp to midnight, allowing it to match the holiday date regardless of pickup time.
 
The functions preserve the original input DataFrames, and `validate="m:1"` ensures that each holiday date matches at most one row in the holiday lookup.
 
### Chosen response
 
I went with Claude's code. Both versions do the same join, but ChatGPT's usage overwrites train_weather and test_weather, so rerunning the cell would join the holidays twice. Claude's version creates train_holidays and test_holidays, which follows our notebook's pattern (train_zones, train_dist, train_weather). Claude also asserts that each holiday date is unique and dedupes repeated names with set().
 
### What I changed and why
 
Didn't change anything in the code. The join kept 400,000 rows for both years (35 to 37 columns: holiday_name and is_holiday). Claude's note says 2024 should show three holiday dates, but our data has four, because Columbus Day is marked as global in the JSON. It's the same mistake Claude made in Prompt 2.
 
 
## Prompt 4:
 
This is the holiday table my code built from the saved Nager.Date API files with global = true, filtered to January, April, July and October:
 
```
pickup_date   holiday_name
2024-01-01    New Year's Day
2024-01-15    Martin Luther King, Jr. Day
2024-07-04    Independence Day
2024-10-14    Columbus Day
2025-01-01    New Year's Day
2025-01-20    Martin Luther King, Jr. Day
2025-07-04    Independence Day
2025-10-13    Columbus Day
```
 
Is anything missing or wrong compared to the official US federal holidays?
 
### Validation
 
I think the table is complete and correct, since it matches the 8 dates ChatGPT gave from the OPM list in Prompt 2.
 
### Response from Claude
 
Nothing is missing or wrong. All eight rows match the official federal holidays for those months, with the right dates. None of them fell on a weekend, so no observed-date shifts were needed. April has no federal holiday, so it's correct that none appear.
 
I was wrong earlier when I said Nager.Date marks Columbus Day as global False. Your file has it as global True, so it's a nationwide holiday in your data. You don't need the US-NY rule to include it, and each year has four flagged days, not three.
 
Two nearby dates aren't federal holidays. Inauguration Day on 2025-01-20 is a holiday only for federal workers in the Washington, D.C. area, and it fell on MLK Day anyway, so your flag already covers that date. The day of mourning for Jimmy Carter on 2025-01-09 was a one-off closure by executive order, not a public holiday, so leaving it out is correct.
 
### Response from ChatGPT
 
Your table is correct and complete for nationwide US federal holidays in January, April, July, and October of 2024 and 2025.
 
There are no missing dates or incorrect entries.
 
I checked against the official U.S. Office of Personnel Management (OPM) schedules.
 
A few clarifications:
 
* April: No nationwide federal holidays in either year.
* January 20, 2025: Inauguration Day also appears on the OPM schedule, but it applies only to eligible federal employees in the Washington, DC area, not nationwide.
* October: Columbus Day is correctly listed on October 14, 2024, and October 13, 2025.
 
For your NYC taxi project, I would keep your existing eight rows exactly as they are. They correctly represent the nationwide holidays in your selected months.
 
### Chosen response
 
Both confirmed that the 8 dates match the official federal holidays, with no missing or wrong entries and no holidays in April. Claude also added that none fell on a weekend, so no observed-date shifts were needed, and corrected its earlier mistake: Columbus Day is global True in our file, so each year has 4 flagged days, not 3.
 
### What I changed and why
 
Didn't change anything. Inauguration Day 2025 falls on MLK Day, so it's already covered, and the January 9, 2025 day of mourning was a one-off closure, not a public holiday, so leaving it out is correct. Our validation also matched: train has 5.29% holiday trips in January, 2.02% in July, 2.61% in October and 0 in April (test: 5.06%, 2.27%, 2.47%, 0), which is a bit below the 3.2% per holiday you'd get if every day had the same number of trips, so holidays have fewer taxi trips than an average day.
 
 
## Prompt 5:
 
Here are two pandas functions that add an is_holiday flag to taxi trips by pickup date: [the load_holidays and add_holidays code from Prompt 3, Claude's response]. Do they keep the row count unchanged, handle two holidays on the same date, and avoid using anything known only after the trip?
 
### Validation
 
I think yes: the left join on a table with one row per date keeps the row count, the groupby handles shared dates, and only the pickup time is used.
 
### Response from Claude
 
Yes on all three. One small caveat about column names is at the end.
 
Row count: unchanged. The merge is a left join, so every trip stays, and validate="m:1" raises an error if any pickup_date shows up more than once in holidays. A duplicate date there would be the only way rows could multiply. The asserts check the count and trip_id afterwards anyway. A trip with a missing pickup time becomes NaT after normalize, finds no match, and gets 0, so it isn't dropped either.
 
Two holidays on one date: handled. groupby("pickup_date") turns them into a single row with both names joined, for example "A; B". set() removes repeated names, and the is_unique assert confirms one row per date before the merge.
 
Leakage: none. The flag depends only on the pickup date, and a public holiday calendar is fixed long before the trip. Nothing comes from dropoff time, fare or trip duration. TLC timestamps are naive New York local time, so normalize() gives the local calendar date. That's the date you want.
 
The caveat: if trips already has a column called pickup_date, holiday_name or is_holiday, you get problems. A pickup_date column is overwritten and then dropped. A holiday_name column makes the merge create holiday_name_x and holiday_name_y, and then out["holiday_name"] raises a KeyError. That won't happen with train_weather as you described it, but it will if you run add_holidays twice on the same dataframe.
 
### Response from ChatGPT
 
Yes. Both functions satisfy your requirements, with one small consideration regarding the definition of nationwide holidays.
 
1. Row count unchanged: Yes. `add_holidays()` uses a left join, and `validate="m:1"` ensures each pickup date matches at most one holiday row. The assertion verifies that the output has the same number of rows as the input.
2. Multiple holidays on the same date: Yes. `load_holidays()` groups by `pickup_date` and combines unique holiday names using `"; ".join(sorted(set(names)))`. This prevents duplicate dates in the lookup table.
3. No future information leakage: Yes. The holiday flag depends only on `tpep_pickup_datetime`, which is known when the trip starts, and a predefined holiday calendar. It does not use trip duration, drop-off time, or any future information.
 
One minor improvement: replace
 
```python
holidays = holidays[holidays["global"] == True]
```
 
with
 
```python
holidays = holidays[holidays["global"].eq(True)]
```
 
This is slightly cleaner pandas style.
 
Overall, your functions are correct for your regression pipeline. The `is_holiday` feature is available at prediction time and is safe to use for both training and testing.
 
### Chosen response
 
Both said yes to all three: the row count stays the same, shared dates are handled, and there's no leakage. I mostly used Claude's answer because it explains why. It also says a trip with a missing pickup time still gets a 0 instead of being dropped, and it warns that running add_holidays twice on the same dataframe would break the holiday_name column.
 
### What I changed and why
 
Didn't change anything. Claude warned that running add_holidays twice on the same dataframe would cause errors, but in our notebook it only runs once, on train_weather and test_weather. I also didn't use ChatGPT's .eq(True) suggestion since it gives the same result.
 
