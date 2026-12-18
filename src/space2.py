"""Placebo in space for the 2x3 design, run in parallel workers.
Usage: python src/space2.py <worker_id> <n_draws>   -> results/space2_<worker_id>.json"""
import json, pickle, sys, time, numpy as np
from analysis import load
from run2 import structure, fit, att, METHODS

wid, n = int(sys.argv[1]), int(sys.argv[2])
F = pickle.load(open("results/fits2_main.pkl", "rb"))
Ylog, trips, meta, kind = load("main")
Y = Ylog.values.astype(float); treated, control = kind == "treated", kind == "control"
post = meta["year"] == 2025
rng = np.random.default_rng(1000 + wid)
ctrl = np.where(control)[0]; k = int(round(0.2 * len(ctrl)))
out = {m: [] for m in METHODS}
for d in range(n):
    t = time.time()
    fake = np.zeros(len(kind), bool); fake[rng.choice(ctrl, k, replace=False)] = True
    Yp, mp = structure(Y, meta, treated | fake, post)
    fp = fit(Yp, mp, ~np.isnan(Yp), params=F["params"], warm=F["state"])
    for m in METHODS:
        out[m].append(float(att(Yp, list(fp[m].values())[0], mp, fake)))
    json.dump(out, open(f"results/space2_{wid}.json", "w"))
    print(wid, d, round(time.time() - t, 1), flush=True)
