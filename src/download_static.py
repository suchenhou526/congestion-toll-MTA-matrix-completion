"""Download the small reference files: the MTA congestion-zone geofence and the MTA subway station list."""
import os
for _d in ("data/raw", "data/processed", "results", "figures"):
    os.makedirs(_d, exist_ok=True)
import requests
for url, out in [("https://data.ny.gov/resource/srxy-5nxn.json", "data/raw/crz_geofence.json"),
                 ("https://data.ny.gov/resource/39hk-dx4f.json?$limit=2000", "data/raw/stations.json")]:
    r = requests.get(url, timeout=120); r.raise_for_status(); open(out, "wb").write(r.content); print("saved", out)
