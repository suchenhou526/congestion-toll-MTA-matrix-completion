"""Label each subway station complex as inside/outside the CRZ and by borough.
CRZ membership uses the MTA CBD geofence (main polygon); cross-checked with the MTA station list's cbd flag."""
import os
for _d in ("data/raw", "data/processed", "results", "figures"):
    os.makedirs(_d, exist_ok=True)
import json
import pandas as pd
from shapely.geometry import shape, Point

def build():
    polys = [shape(r["polygon"]) for r in json.load(open("data/raw/crz_geofence.json"))]
    zone = max(polys, key=lambda g: g.area)  # main zone polygon; small ones are excluded roadways
    st = pd.DataFrame(json.load(open("data/raw/stations.json")))
    st["lat"] = st.gtfs_latitude.astype(float); st["lon"] = st.gtfs_longitude.astype(float)
    st["in_geofence"] = [zone.contains(Point(x, y)) for x, y in zip(st.lon, st.lat)]
    cx = (st.groupby("complex_id")
            .agg(name=("stop_name", "first"), borough=("borough", "first"),
                 lat=("lat", "mean"), lon=("lon", "mean"),
                 in_crz=("in_geofence", "any"), cbd_flag=("cbd", lambda s: (s == "true").any()))
            .reset_index())
    return cx

if __name__ == "__main__":
    cx = build()
    print(len(cx), "complexes;", cx.in_crz.sum(), "inside CRZ by geofence;", cx.cbd_flag.sum(), "by MTA flag")
    print("disagreements:\n", cx[cx.in_crz != cx.cbd_flag][["complex_id", "name", "borough", "lat"]])
    cx.to_csv("data/processed/complexes.csv", index=False)
