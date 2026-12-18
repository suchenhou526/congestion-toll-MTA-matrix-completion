# Data

All data are public on [NY Open Data](https://data.ny.gov). No account or API key is needed.

Running `python run_all.py` from the top of the repository downloads everything into `data/raw/`
(about 180 files, roughly 200 MB) and builds `data/processed/`. Neither folder is committed to the repository.
To download the data only, run these from the top of the repository (with `src` on `PYTHONPATH`):

```
python src/download_static.py
python src/stations.py
python src/download.py 6
python src/download_extra.py
```

| Dataset | ID | What we use |
|---|---|---|
| MTA Subway Origin-Destination Ridership Estimate: 2023 | `uhf3-t34z` | trips by origin, destination, month, day of week, hour |
| MTA Subway Origin-Destination Ridership Estimate: 2024 | `jsu2-fbtj` | same |
| MTA Subway Origin-Destination Ridership Estimate: 2025 | `y2qv-fytt` | same |
| MTA Central Business District Geofence: Beginning June 2024 | `srxy-5nxn` | the Congestion Relief Zone polygon |
| MTA Subway Stations | `39hk-dx4f` | station complex coordinates and borough |
| MTA Subway Hourly Ridership: 2020–2024 | `wujg-7c2s` | daily entries by station, 2023–2024 (descriptive figures) |
| MTA Subway Hourly Ridership: Beginning 2025 | `5wq4-mkjj` | daily entries by station, 2025 (descriptive figures) |

The origin-destination files have over 100 million rows per year, so `src/download.py` asks the Open Data API
to add up trips on the server. For each month it sends one query per destination group (stations inside the zone,
stations outside Manhattan, Manhattan stations north of the zone) and gets back trips by origin station, day of
week and hour. Each query is saved as its own file, so an interrupted download resumes where it stopped.
