# Task 2.3: Zone-to-zone distance from the shapefile
By: Adja Boye

## Prompt 1:

We need a distance known before the trip, so we can't use trip_distance. Should we use straight-line distance between zone centroids, haversine on latitude/longitude, or a routing service such as OSRM? What are the trade-offs for a two-week course project?

### Validation

I think the LLMs will tell me to use the straight-line distance between zone centroids, because it is simple, fast and doesn't need an external service. I checked this in the notebook ("Validation check for Prompt 1"). The table has 69,169 pairs (263 × 263 zones) and no negative distances. JFK Airport to Times Sq/Theatre District gives 20.9 km and LaGuardia Airport to Times Sq gives 9.5 km. After the join, train and test still have 400,000 trips each. The 4,290 train and 3,120 test trips without a distance are exactly the trips in zones 264 and 265, which have no shape in the shapefile.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

## Prompt 2:

What coordinate system and units does the TLC taxi zone shapefile use, and how do we get kilometres?

### Validation

I think the LLMs will say NY State Plane Long Island (EPSG:2263), in feet, and that we multiply by 0.0003048 to get km. I checked the shapefile's own .prj file in the notebook ("Validation check for Prompt 2"): it is NAD83 / New York Long Island (ftUS), EPSG:2263, and the unit is the US survey foot. A US survey foot is 0.3048006 m instead of 0.3048 m, so using 0.0003048 changes the distance by about 2 mm per km, which doesn't matter for us.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why

## Prompt 3:

Trips that start and end in the same zone get a centroid distance of 0 km. Should we keep 0, or use something like half the zone's width?

### Validation

I'm not sure about this one. I think we should keep 0 for now and test another value later in the transformation step. I checked how many trips this affects in the notebook ("Validation check for Prompt 3"): same-zone trips are 5.13% of train (20,529) and 4.79% of test (19,168). They all get 0 km, but their median metered trip_distance is about 0.5 miles (about 0.8 km), so 0 km underestimates them.

### Response from Claude

### Response from ChatGPT

### Chosen response

### What I changed and why
