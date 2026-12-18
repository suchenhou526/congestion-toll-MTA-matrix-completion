#!/usr/bin/env bash
# Reproduces the full analysis and all figures (macOS/Linux). Cross-platform: python run_all.py
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=src
mkdir -p data/raw data/processed results figures
python src/download_static.py      # geofence + station list
python src/stations.py             # label stations inside / outside the zone
python src/download.py 6           # origin-destination trips, aggregated on the server
python src/build_matrix.py         # build the matrices
python src/run.py main 200         # tuning, estimate, placebo tests, +5% check
python src/run.py plusuptown 0     # robustness: controls also include uptown Manhattan destinations
python src/run.py uptown 0         # extra check: only uptown Manhattan destinations as controls
python src/figures.py              # figures 1-4
python src/download_extra.py       # data for the descriptive figures
python src/figures_extra.py        # figures 5-8
python src/figure_matrix.py        # figure 0 (the matrix and its blocks)
# 2x3 design (professor's structure): columns = 2023-24 | 2025 with toll | 2025 without toll
python src/run2.py main 0                       # tuning, ATT/ATC, placebo in time
python src/space2.py 0 50 & python src/space2.py 1 50; wait   # placebo in space, 2 workers x 50 draws
python - <<'PY'
import json
r=json.load(open("results/results2_main.json"))
r["placebo_space"]={m: json.load(open("results/space2_0.json"))[m]+json.load(open("results/space2_1.json"))[m] for m in r["effect"]}
json.dump(r,open("results/results2_main.json","w"),indent=1)
PY
python src/run2.py plusuptown -1                # robustness: uptown Manhattan added to controls
python src/figures2.py                          # *_2x3.png figures
