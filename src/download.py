"""Download origin-destination trips from NY Open Data, aggregated on the server.
For every origin station outside the CRZ, sums estimated average trips by month x day of week x hour into three
destination groups: inside the CRZ (treated), outside Manhattan (control), Manhattan north of the CRZ (robustness).
Output: data/raw/od_<year>_<group>_<month>.csv (one file per query, so the download can resume)."""
import os
for _d in ("data/raw", "data/processed", "results", "figures"):
    os.makedirs(_d, exist_ok=True)
import os, sys, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor

DATASETS = {2023: "uhf3-t34z", 2024: "jsu2-fbtj", 2025: "y2qv-fytt"}
BASE = "https://data.ny.gov/resource/{}.json"

def groups():
    cx = pd.read_csv("data/processed/complexes.csv", dtype={"complex_id": str})
    ids = lambda m: ",".join(f"'{c}'" for c in cx[m].complex_id)
    crz = cx.in_crz
    return ids(crz), {"crz": ids(crz),
                      "outside_manhattan": ids(cx.borough != "M"),
                      "uptown_manhattan": ids((cx.borough == "M") & ~crz)}

def fetch(year, group, dest_ids, crz_ids, month):
    out = f"data/raw/od_{year}_{group}_{month:02d}.csv"
    if os.path.exists(out):
        return out
    rows, offset = [], 0
    while True:
        q = {"$select": "origin_station_complex_id as origin, day_of_week, hour_of_day as hour, "
                        "sum(estimated_average_ridership) as trips",
             "$where": f"month={month} AND destination_station_complex_id in ({dest_ids}) "
                       f"AND origin_station_complex_id not in ({crz_ids})",
             "$group": "origin, day_of_week, hour_of_day", "$order": "origin, day_of_week, hour_of_day",
             "$limit": 50000, "$offset": offset}
        for attempt in range(5):
            try:
                r = requests.get(BASE.format(DATASETS[year]), params=q, timeout=600); r.raise_for_status(); break
            except Exception as e:
                print("retry", year, group, month, e, flush=True); time.sleep(10 * (attempt + 1))
        else:
            raise RuntimeError(f"failed {year} {group} {month}")
        page = r.json(); rows += page
        if len(page) < 50000:
            break
        offset += 50000
    df = pd.DataFrame(rows); df.insert(0, "month", month); df.insert(0, "year", year)
    df.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out)
    print("done", out, len(df), flush=True)
    return out

if __name__ == "__main__":
    crz_ids, g = groups()
    jobs = [(y, k, v, crz_ids, m) for y in DATASETS for k, v in g.items() for m in range(1, 13)]
    with ThreadPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        list(ex.map(lambda a: fetch(*a), jobs))
    print("ALL DONE", flush=True)
