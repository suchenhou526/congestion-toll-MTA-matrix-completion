"""Run the full analysis: tuning on the Jul-Dec 2024 treated block, effect estimate, placebo tests, semi-synthetic
check, uptown-control robustness. Writes results/*.json and results/*.pkl used by src/figures.py."""
import json, pickle, sys, numpy as np, pandas as pd
from analysis import load, fit_all, errors, aggregate_effect

rng = np.random.default_rng(2026)
METHODS = ["did", "rank1", "hard", "soft", "als"]

def tune(Y, meta, kind):
    treated, control = kind == "treated", kind == "control"
    post = meta["year"] == 2025
    hold_cols = (meta["year"] == 2024) & (meta["month"] >= 7)
    obs = ~np.isnan(Y) & ~(treated[:, None] & (post | hold_cols)[None, :])
    hold = ~np.isnan(Y) & treated[:, None] & hold_cols[None, :]
    fits = fit_all(Y, obs, meta, control)
    table, best, curves = [], {}, {}
    for m, d in fits.items():
        curves[m] = {str(s): errors(Y, L, hold) for s, L in d.items()}
        s_best = min(d, key=lambda s: errors(Y, d[s], hold)[0])
        rmse, me = errors(Y, d[s_best], hold)
        best[m] = s_best; table.append(dict(method=m, setting=str(s_best), rmse=rmse, mean_error=me,
                                            pct_error_total=aggregate_effect(Y, d[s_best], treated, hold_cols)))
    # monthly hold-out errors (holiday-month check) for the tuned methods
    monthly = {m: {int(mo): errors(Y, fits[m][best[m]], hold & (meta["month"] == mo)[None, :])
                   for mo in range(7, 13)} for m in METHODS}
    holdout_pred = {m: fits[m][best[m]] for m in METHODS}
    return pd.DataFrame(table), best, curves, monthly, holdout_pred, hold, hold_cols

def estimate(Y, meta, kind, params, rows_hidden, cols_hidden, base_obs=None, seed=0, warm=None, return_state=False):
    obs = ~np.isnan(Y) & ~(rows_hidden[:, None] & cols_hidden[None, :])
    if base_obs is not None: obs &= base_obs
    control_for_did = (kind == "control") & ~rows_hidden
    fits, state = fit_all(Y, obs, meta, control_for_did, params=params, seed=seed, warm=warm, return_state=True)
    L = {m: list(fits[m].values())[0] for m in METHODS}
    return (L, state) if return_state else L

def main(tag="main", n_space=200):
    Ylog, trips, meta, kind = load(tag)
    Y = Ylog.values.astype(float)
    treated, control = kind == "treated", kind == "control"
    post = meta["year"] == 2025
    print(tag, "matrix", Y.shape, "treated rows", treated.sum(), flush=True)

    table, best, curves, monthly, holdout_pred, hold, hold_cols = tune(Y, meta, kind)
    params = {"hard": best["hard"], "soft": best["soft"], "als": best["als"]}
    print(table.to_string(index=False), flush=True)

    # main estimate: treated rows hidden in 2025
    L, state = estimate(Y, meta, kind, params, treated, post, return_state=True)
    effect = {m: aggregate_effect(Y, L[m], treated, post) for m in METHODS}
    by_band = {m: {b: aggregate_effect(Y, L[m], treated, post & (meta["band"] == b)) for b in np.unique(meta["band"])}
               for m in METHODS}
    by_month = {m: {int(mo): aggregate_effect(Y, L[m], treated, post & (meta["month"] == mo)) for mo in range(2, 13)}
                for m in METHODS}
    # per-origin effect (for the map)
    origins = Ylog.index.get_level_values("origin").values
    by_origin = {m: {o: aggregate_effect(Y, L[m], treated & (origins == o), post) for o in origins[treated]}
                 for m in METHODS}
    print("effect", effect, flush=True)

    seeds, placebo_time, placebo_space, semi = {}, {}, {m: [] for m in METHODS}, {}
    light = n_space == 0   # robustness runs: tuning + main estimate only
    for s in ([] if light else range(1, 5)):  # sensitivity to ALS's random start
        Ls = estimate(Y, meta, kind, params, treated, post, seed=s)
        for m in ["hard", "soft", "als"]:
            seeds.setdefault(m, []).append(aggregate_effect(Y, Ls[m], treated, post))

    # placebo in time: only data through Dec 2024; pretend the toll started in month s of 2024
    pre = meta["year"] <= 2024
    placebo_time = {m: {} for m in METHODS}
    for s in ([] if light else range(1, 13)):
        cols_h = (meta["year"] == 2024) & (meta["month"] >= s)
        Lp = estimate(Y[:, pre], {k: v[pre] for k, v in meta.items()}, kind, params, treated, cols_h[pre])
        for m in METHODS:
            placebo_time[m][s] = aggregate_effect(Y[:, pre], Lp[m], treated, cols_h[pre])
    print("placebo time done", placebo_time, flush=True)

    # placebo in space: 20% of control rows relabelled as treated (real treated rows stay hidden in 2025)
    ctrl_idx = np.where(control)[0]; n_fake = int(round(0.2 * len(ctrl_idx)))
    placebo_space = {m: [] for m in METHODS}
    base_obs = ~(treated[:, None] & post[None, :])
    for d in range(n_space):
        fake = np.zeros(len(kind), bool); fake[rng.choice(ctrl_idx, n_fake, replace=False)] = True
        Lp = estimate(Y, meta, kind, params, fake, post, base_obs=base_obs, warm=state)
        for m in METHODS:
            placebo_space[m].append(aggregate_effect(Y, Lp[m], fake, post))
        if d % 20 == 0: print("space draw", d, flush=True)

    # semi-synthetic: +5% on the hidden Jul-Dec 2024 treated block
    Y5 = Y.copy(); Y5[hold] = np.log1p(np.expm1(Y[hold]) * 1.05)
    semi = {m: aggregate_effect(Y5, holdout_pred[m], treated, hold_cols) for m in METHODS}

    res = dict(tag=tag, shape=list(Y.shape), n_treated=int(treated.sum()), params={k: str(v) for k, v in params.items()},
               tuning=table.to_dict("records"), monthly_holdout=monthly, effect=effect, by_band=by_band,
               by_month=by_month, seeds=seeds, placebo_time=placebo_time, placebo_space=placebo_space, semi_synthetic=semi)
    json.dump(res, open(f"results/results_{tag}.json", "w"), indent=1, default=float)
    pickle.dump(dict(L=L, holdout_pred=holdout_pred, curves=curves, by_origin=by_origin, Y=Y, meta=meta, kind=kind,
                     origins=origins, best=best), open(f"results/fits_{tag}.pkl", "wb"))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main", int(sys.argv[2]) if len(sys.argv) > 2 else 200)
