"""Reproduce the whole analysis and every figure with one command:

    python run_all.py

Works on Windows, macOS and Linux (run it from this folder, e.g. in the VS Code terminal).
Downloads the data from NY Open Data (no account or key needed), builds the matrices, runs all
methods and checks, and writes the figures to figures/. Takes several hours on a laptop, mostly for
the placebo tests. Steps whose output already exists are skipped by the download scripts.
"""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
for d in ["data/raw", "data/processed", "results", "figures"]:
    (ROOT / d).mkdir(parents=True, exist_ok=True)
ENV = dict(os.environ, PYTHONPATH=str(ROOT / "src"))


def step(*args):
    print("\n>>> python", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], check=True, env=ENV)


# 1. data
step("src/download_static.py")       # zone geofence + station list
step("src/stations.py")              # label stations inside / outside the zone
step("src/download.py", "6")         # origin-destination trips, summed on the server
step("src/build_matrix.py")          # matrices (main + uptown-control versions)

# 2. first design (2 x 2: columns are time only) -- kept for comparison
step("src/run.py", "main", "200")
step("src/run.py", "plusuptown", "0")
step("src/run.py", "uptown", "0")
step("src/figures.py")
step("src/download_extra.py")        # data for the descriptive (no-model) figures
step("src/figures_extra.py")
step("src/figure_matrix.py")
step("src/figure_zone_map.py")

# 3. main design (2 x 3: 2023-24 | 2025 with toll | 2025 without toll), reported in README.md
step("src/run2.py", "main", "0")      # tuning, estimates, fake start dates
workers = [subprocess.Popen([sys.executable, "src/space2.py", str(w), "50"], env=ENV) for w in (0, 1)]
for p in workers:                     # fake flows: 2 workers x 50 draws
    if p.wait() != 0:
        sys.exit("space2.py failed")
r = json.load(open("results/results2_main.json"))
r["placebo_space"] = {m: json.load(open("results/space2_0.json"))[m] + json.load(open("results/space2_1.json"))[m]
                      for m in r["effect"]}
json.dump(r, open("results/results2_main.json", "w"), indent=1)
step("src/run2.py", "plusuptown", "-1")   # robustness: uptown Manhattan added to the controls
step("src/figures2.py")                   # the *_2x3.png figures used in README.md

print("\nDone. Figures are in figures/, result summaries in results/.")
