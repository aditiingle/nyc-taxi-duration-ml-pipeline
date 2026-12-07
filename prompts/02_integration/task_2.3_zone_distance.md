# Task 2.3: Zone-to-zone distance from the shapefile
By: Adja Boye

LLMs used: Claude Haiku 5.5 (incognito chat) and ChatGPT (free version). The Security Audit at the end of Claude's second answer comes from my account's custom instructions.

## Prompt 1:

We need a distance known before the trip, so we can't use trip_distance. Should we use straight-line distance between zone centroids, haversine on latitude/longitude, or a routing service such as OSRM? What are the trade-offs for a two-week course project?

### Validation

I think the LLMs will tell me to use the straight-line distance between zone centroids, because it is simple, fast and doesn't need an external service. I checked this in the notebook ("Validation check for Prompt 1"). The table has 69,169 pairs (263 × 263 zones) and no negative distances. JFK Airport to Times Sq/Theatre District gives 20.9 km and LaGuardia Airport to Times Sq gives 9.5 km. After the join, train and test still have 400,000 trips each. The 4,290 train and 3,120 test trips without a distance are exactly the trips in zones 264 and 265, which have no shape in the shapefile.

### Response from Claude

For a two-week project, use haversine distance between zone centroids. Straight-line distance between centroids and haversine on their latitude and longitude are the same thing, so the real choice is between haversine and OSRM. Haversine takes minutes to implement, needs no extra infrastructure, and runs reproducibly. Its weakness is that it ignores the road network, so a trip from Midtown to Astoria looks shorter than it really is when a river or a bridge sits in between, and a centroid can fall in an odd spot for large or irregular zones like airports and parks.

OSRM gives road distances and is more realistic, but it needs a Docker setup, an OpenStreetMap extract of the NYC area, and a processing step that can take hours. Its public demo server is not meant for bulk jobs. Since pickup and dropoff zones are known before the trip starts, you only need a lookup table of zone-pair distances, roughly 263 by 263 pairs, so the OSRM cost is smaller than it sounds. Still, for a course project the setup risk is high.

I'd start with haversine as the main feature, then add a detour factor (for example, multiplying by 1.3) or let the model learn the correction. If you have spare time, compare haversine against OSRM on a sample of zone pairs to show how much the simpler method loses. The centroids need the taxi zone shapefile, since the lookup CSV from the TLC only has names and boroughs, and you should set a rule for same-zone trips, which otherwise get a distance of zero.

### Response from ChatGPT

For a two-week course project, I recommend using straight-line distance between taxi zone centroids (haversine distance).

It provides a good balance between simplicity, computational efficiency, and usefulness.

The three options have different trade-offs:

| Method | Advantages | Disadvantages |
|---|---|---|
| Zone centroid distance | Simple, fast, no external API required | Underestimates actual road distance |
| Haversine distance | Accurate calculation of geographic distance using Earth's curvature | Still ignores roads, traffic, and street layout |
| OSRM routing | Estimates actual road distance using the road network | More setup, API requests, rate limits, and processing time |

One important distinction: zone centroid distance and haversine distance are not really competing methods. You can calculate the haversine distance using the latitude and longitude of each zone's centroid.

I would implement it as follows:

Obtain the latitude and longitude of each NYC taxi zone centroid from the TLC taxi zone shapefile.

Match pickup and drop-off locations to their respective zone centroids.

Calculate the haversine distance between the two coordinates.

Add the result as a new feature, for example, zone_distance_km.

Example Python implementation:

```python
from math import radians, sin, cos, sqrt, atan2

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Earth's radius in km

    lat1, lon1 = radians(lat1), radians(lon1)
    lat2, lon2 = radians(lat2), radians(lon2)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = sin(dlat / 2)**2 + cos(lat1) * cos(lat2) * sin(dlon / 2)**2

    return 2 * R * atan2(sqrt(a), sqrt(1 - a))
```

My recommendation is to avoid OSRM for this project. Although it provides more realistic road distances, the additional complexity probably isn't justified given your two-week timeline.

You should also remember that centroid distance is an approximation: two trips between the same zones will receive the same distance, even if their actual pickup and drop-off locations differ.

Finally, since you are predicting trip duration, this feature is particularly useful for both Linear Regression and KNN. You can compare their RMSE with and without zone_distance_km to measure its contribution.

One final consideration: Keep the feature consistent between training (2024) and testing (2025), and calculate it without using any information from the actual trip outcome.

### Chosen response (human judgment)

Both LLMs agreed with my expected answer: use the distance between zone centroids and don't use OSRM, because setting it up is too risky for our timeline. I kept the straight-line distance in the projected coordinates (EPSG:2263) instead of switching to haversine. Both LLMs said the two methods are basically the same thing. They aren't exactly the same, but across a city the size of NYC the difference is tiny. Our version is also simpler, because we don't need to convert to latitude/longitude.

### What I changed and why

I didn't change the method. I didn't use Claude's 1.3 detour factor, because multiplying every distance by the same number doesn't help our models: Linear Regression just learns a smaller coefficient, and KNN scales the feature anyway. ChatGPT's table lists "zone centroid distance" and "haversine" as two methods with different accuracy, but it then says itself that they are the same idea, so I didn't take the table into account. Both LLMs' warning that centroid distance ignores roads, rivers and bridges is true, so I'll mention it as a limitation on the slides. My spot checks show the distances are reasonable for a straight line: 20.9 km from JFK to Times Square and 9.5 km from LaGuardia to Times Square.

## Prompt 2:

What coordinate system and units does the TLC taxi zone shapefile use, and how do we get kilometres?

### Validation

I think the LLMs will say NY State Plane Long Island (EPSG:2263), in feet, and that we multiply by 0.0003048 to get km. I checked the shapefile's own .prj file in the notebook ("Validation check for Prompt 2"): it is NAD83 / New York Long Island (ftUS), EPSG:2263, and the unit is the US survey foot. A US survey foot is 0.3048006 m instead of 0.3048 m, so using 0.0003048 changes the distance by about 2 mm per km, which doesn't matter for us.

### Response from Claude

The TLC taxi zone shapefile uses NAD83 / New York Long Island (ftUS), which is EPSG:2263, with coordinates in US survey feet. Check this by printing zones.crs after loading, since the file's projection metadata is the authority.

To get kilometres, compute distances in the projected coordinates, then convert feet to metres and divide by 1000. Use the US survey foot (0.3048006096 m), not the international foot (0.3048 m), because the difference is about 2 parts per million. Computing centroids in the projected CRS is also more accurate than in latitude and longitude. Your centroid-based haversine approach should take centroids from this projected layer, then convert to latitude and longitude only if you need haversine for comparison.

```python
import os
import geopandas as gpd
import numpy as np
from scipy.spatial.distance import cdist

path = os.environ.get("TAXI_ZONES_PATH", "taxi_zones.shp")
zones = gpd.read_file(path).to_crs(epsg=2263)

cent = zones.geometry.centroid
xy = np.column_stack([cent.x.values, cent.y.values])

dist_ft = cdist(xy, xy)
dist_km = dist_ft * 0.3048006096 / 1000

location_ids = zones["LocationID"].values
dist_km_df = pd.DataFrame(dist_km, index=location_ids, columns=location_ids)
```

This needs import pandas as pd added to the imports, and the matrix is indexed by LocationID so you can look up pickup and dropoff pairs directly.

Security Audit Summary:
Injections: Not applicable. No user input reaches shell commands, SQL or HTML.
Secret Handling: No credentials in code. The file path comes from the TAXI_ZONES_PATH environment variable with a local default.
Input Validation: The shapefile is trusted local data. Check that LocationID values match the trip records before joining, and that the distance matrix is 263 by 263.
Edge-case Warnings: Same-zone pairs will show zero distance, so set a rule for them as mentioned earlier.

### Response from ChatGPT

The NYC TLC taxi zone shapefile uses EPSG:2263 (NAD83 / New York Long Island, US Survey Feet).

This means its coordinates are projected X/Y coordinates measured in US Survey Feet, not latitude/longitude.

Source Cooperative
+1

To get kilometres, you have two options:

Convert the projected coordinates from feet to kilometres.

Convert the coordinates to latitude/longitude (EPSG:4326) and calculate haversine distance.

I recommend the second option because it fits your original approach.

Here is how to do it with GeoPandas:

```python
import geopandas as gpd
from math import radians, sin, cos, sqrt, atan2

# Load taxi zones
zones = gpd.read_file("taxi_zones.shp")

# Calculate centroids in the original projected CRS
zones["centroid"] = zones.geometry.centroid

# Convert centroids to latitude/longitude
centroids = gpd.GeoSeries(
    zones["centroid"],
    crs=zones.crs
).to_crs("EPSG:4326")

zones["longitude"] = centroids.x
zones["latitude"] = centroids.y
```

Then calculate the haversine distance using the function from the previous answer.

If you choose direct conversion instead:

1 US Survey Foot = 0.3048006096 metres

Distance (km) = Distance (feet) × 0.0003048006

Important: Calculate centroids before converting to EPSG:4326. This avoids calculating centroids directly in a geographic coordinate system.

For your project, I would use EPSG:2263 for centroid calculations, EPSG:4326 for haversine calculations, and store the final feature as zone_distance_km.

Official data source: NYC TLC Trip Record Data.

### Chosen response (human judgment)

Both LLMs gave the same coordinate system as my expected answer and as the file itself: EPSG:2263, in US survey feet. I followed Claude's answer: stay in the projected coordinates and convert feet to km. ChatGPT recommended converting to latitude/longitude and using haversine, but that adds a step and gives almost the same result over NYC, so I didn't follow it.

### What I changed and why

Both LLMs pointed out that the unit is the US survey foot (0.3048006096 m), not the international foot (0.3048 m) that I expected. I checked the .prj file and they are right, so I changed FEET_TO_KM in the notebook to 0.0003048006096. The distances barely change (about 2 mm per km), but the conversion now matches the unit in the file. Claude's reason for using the survey foot ("because the difference is about 2 parts per million") doesn't really make sense, since a difference that small is actually a reason it doesn't matter. Its advice to check zones.crs is what we already do in the validation cell.

## Prompt 3:

Trips that start and end in the same zone get a centroid distance of 0 km. Should we keep 0, or use something like half the zone's width?

### Validation

I'm not sure about this one. I think we should keep 0 for now and test another value later in the transformation step. I checked how many trips this affects in the notebook ("Validation check for Prompt 3"): same-zone trips are 5.13% of train (20,529) and 4.79% of test (19,168). They all get 0 km, but their median metered trip_distance is about 0.5 miles (about 0.8 km), so 0 km underestimates them.

### Response from Claude

Don't keep zero. A same-zone trip still covers real distance, and zero tells the model that these trips are free. Since many NYC trips stay inside one zone, especially in Manhattan, this would bias the feature for a large share of the data.

Use a per-zone estimate from the zone's geometry instead. The simplest option is half the zone's width, or equivalently sqrt(area) / 2. A rough alternative is the zone's equivalent radius, sqrt(area / π), which gives the average distance from the centre to a point in a circle of the same area. Either way, compute it from the zone's polygon in the projected CRS, then convert square feet to square kilometres. Since this depends only on the shapefile, it does not leak information from the test set.

Also add a binary same_zone flag. That lets the model learn a separate offset for these trips and shows you how much they contribute to the error. Before settling on a formula, check the RMSE for same-zone trips on the 2024 training data. If the estimate is close to the typical trip length in that zone, the rule is working.

### Response from ChatGPT

I recommend keeping 0 km rather than replacing it with half the zone's width.

The reason is that your feature represents the straight-line distance between pickup and drop-off zone centroids. If both locations belong to the same zone, their centroids are identical, so the calculated distance is correctly 0.

However, 0 does not mean the taxi travelled no distance. It means your feature cannot capture the distance within that zone.

Using half the zone's width would introduce an arbitrary estimate because:

NYC taxi zones have different shapes and sizes.

Pickup and drop-off locations could be very close or far apart within the same zone.

It could introduce artificial distances that do not reflect actual trips.

For your project, I suggest:

Keep zone_distance_km = 0 for trips within the same zone.

Add a binary feature called same_zone (1 if pickup and drop-off zones match, otherwise 0).

Compare model RMSE with and without this feature.

This also gives your models additional information about the type of trip.

One important limitation: KNN uses distances between feature vectors, so many zero values could affect its predictions. Make sure you scale your numerical features before training KNN.

In short, keep the mathematically correct zero and let your models learn whether same-zone trips have different durations.

### Chosen response (human judgment)

The two LLMs disagreed here. Claude said not to keep 0 and to use half the zone's width (sqrt(area) / 2) instead. ChatGPT said to keep 0. For integration I went with ChatGPT's answer and my expected answer: keep 0. Integration should only join the data, and the baseline has to train on the raw integrated table, so changing the distance or adding new features belongs to the transformation step. Both LLMs suggested a same_zone flag, so I'm passing that on to the transformation step.

### What I changed and why

I didn't change the integration code. My validation backs up Claude's concern: same-zone trips have a median metered distance of about 0.8 km, not 0. But Claude exaggerates how many trips this affects ("many NYC trips"). In our data it is 5.13% of train and 4.79% of test. I'm leaving two ideas for the transformation step, to be compared with RMSE: the same_zone flag (both LLMs) and the sqrt(area) / 2 estimate (Claude). ChatGPT's point about scaling features before KNN is also important for the modelling step.
