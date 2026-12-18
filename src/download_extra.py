"""Extra downloads for the descriptive figures.
1. Trips into each station inside the CRZ from origins outside it (OD data grouped by destination).
2. Daily subway entries at stations inside vs outside the CRZ (MTA Subway Hourly Ridership), for day-of-year plots.
Outputs go to data/raw/ (one file per query, so the download can resume)."""
import os
for _d in ("data/raw", "data/processed", "results", "figures"):
    os.makedirs(_d, exist_ok=True)
import os, time, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from download import DATASETS, BASE, groups

HOURLY = {2023: "wujg-7c2s", 2024: "wujg-7c2s", 2025: "5wq4-mkjj"}

def get(url, q):
    for attempt in range(6):
        try:
            r = requests.get(url, params=q, timeout=900); r.raise_for_status(); return r.json()
        except Exception as e:
            print("retry", e.__class__.__name__, flush=True); time.sleep(10 * (attempt + 1))
    raise RuntimeError("failed")

def od_by_destination(year, month, crz):
    out = f"data/raw/oddest_{year}_{month:02d}.csv"
    if os.path.exists(out): return
    rows, off = [], 0
    while True:
        page = get(BASE.format(DATASETS[year]), {
            "$select": "destination_station_complex_id as dest, day_of_week, hour_of_day as hour, "
                       "sum(estimated_average_ridership) as trips",
            "$where": f"month={month} AND destination_station_complex_id in ({crz}) "
                      f"AND origin_station_complex_id not in ({crz})",
            "$group": "dest, day_of_week, hour_of_day", "$order": "dest, day_of_week, hour_of_day",
            "$limit": 50000, "$offset": off})
        rows += page
        if len(page) < 50000: break
        off += 50000
    df = pd.DataFrame(rows); df.insert(0, "month", month); df.insert(0, "year", year)
    df.to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); print("done", out, flush=True)

def daily_entries(year, month, crz):
    out = f"data/raw/daily_{year}_{month:02d}.csv"
    if os.path.exists(out): return
    start = f"{year}-{month:02d}-01T00:00:00"
    end = f"{year + (month == 12)}-{month % 12 + 1:02d}-01T00:00:00"
    rows = []
    for zone, op in [("inside", "in"), ("outside", "not in")]:
        page = get(BASE.format(HOURLY[year]), {
            "$select": "date_trunc_ymd(transit_timestamp) as day, sum(ridership) as entries",
            "$where": f"transit_timestamp >= '{start}' AND transit_timestamp < '{end}' "
                      f"AND station_complex_id {op} ({crz})",
            "$group": "day", "$limit": 50000})
        rows += [dict(r, zone=zone) for r in page]
    pd.DataFrame(rows).to_csv(out + ".tmp", index=False); os.replace(out + ".tmp", out); print("done", out, flush=True)

if __name__ == "__main__":
    crz, _ = groups()
    jobs = [(f, y, m) for f in (od_by_destination, daily_entries) for y in (2023, 2024, 2025) for m in range(1, 13)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda a: a[0](a[1], a[2], crz), jobs))
    print("ALL DONE", flush=True)
