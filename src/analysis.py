"""Tuning, effect estimate and validation, following the approved proposal (Dec 2, 2026)."""
import json, numpy as np, pandas as pd
from methods import hard_impute, soft_impute_path, als, did_baseline

def load(tag="main"):
    Ylog = pd.read_pickle(f"data/processed/Y_{tag}.pkl")
    trips = pd.read_pickle(f"data/processed/trips_{tag}.pkl")
    keep = ~((Ylog.columns.get_level_values("year") == 2025) & (Ylog.columns.get_level_values("month") == 1))
    Ylog, trips = Ylog.loc[:, keep], trips.loc[:, keep]  # January 2025 dropped (toll began Jan 5)
    cols = Ylog.columns
    meta = dict(year=cols.get_level_values("year").values, month=cols.get_level_values("month").values,
                band=cols.get_level_values("band").values)
    meta["slot"] = np.array([f"{m:02d}_{b}" for m, b in zip(meta["month"], meta["band"])])
    kind = Ylog.index.get_level_values("kind").values
    return Ylog, trips, meta, kind

def aggregate_effect(Y, L, rows, cols_mask):
    """% change in total trips over the given cells: sum(observed trips)/sum(predicted trips) - 1."""
    m = rows[:, None] & cols_mask[None, :] & ~np.isnan(Y)
    obs_trips = np.expm1(Y[m]).sum(); pred_trips = np.expm1(L[m]).sum()
    return obs_trips / pred_trips - 1

def errors(Y, L, m):
    d = (Y - L)[m]
    return float(np.sqrt(np.mean(d ** 2))), float(np.mean(d))

# hyperparameter grids
KS = list(range(0, 9))                     # hard-impute rank (0 = fixed effects only)
ALS_KS = [1, 2, 4, 6, 8, 12]
ALS_LAMS = [1, 3, 10, 30]
LAM_FRACS = [float(f) for f in np.geomspace(0.1, 0.0003, 15)]  # soft-impute lambda / top singular value
TOL = 1e-5

def fit_all(Y, obs, meta, control_rows, params=None, seed=0, warm=None, return_state=False):
    """Fit every method. params=None: {method: {setting: fit}} over the grid; else only the tuned settings."""
    import methods
    bands = sorted(set(meta["band"]))
    methods.GROUPS = np.array([bands.index(b) for b in meta["band"]])   # row levels differ by band
    Yf = np.where(np.isnan(Y), 0, Y)
    smax = np.linalg.svd(np.where(obs, Yf, 0), compute_uv=False)[0]
    out = {"did": {None: did_baseline(Yf, obs, meta["year"], meta["slot"], control_rows)},
           "rank1": {1: hard_impute(Yf, obs, 1, fe=False, tol=TOL, iters=1000)}}   # pure rank 1, no fixed effects
    if params is None:
        out["hard"] = {k: hard_impute(Yf, obs, k, tol=TOL, iters=600) for k in KS}
        path = soft_impute_path(Yf, obs, [smax * f for f in LAM_FRACS], tol=TOL, iters=600)
        out["soft"] = {f: L for f, L in zip(LAM_FRACS, path.values())}      # both in decreasing lambda
        out["als"] = {(k, l): als(Yf, obs, k, l, seed=seed) for k in ALS_KS for l in ALS_LAMS}
    else:
        # warm: low-rank state from the main fit (same matrix shape) to speed up placebo refits
        w = warm or {}
        fh, Lh = hard_impute(Yf, obs, params["hard"], tol=TOL, iters=600, L0=w.get("hard"), return_state=True)
        grid = [params["soft"]] if "soft" in w else list(np.geomspace(0.1, params["soft"], 5))
        path, Ls = soft_impute_path(Yf, obs, [smax * f for f in grid], tol=TOL, iters=600,
                                    L0=w.get("soft"), return_state=True)
        k, l = params["als"]
        fa, UV = als(Yf, obs, k, l, seed=seed, UV0=w.get("als"), return_state=True)
        out["hard"] = {params["hard"]: fh}; out["soft"] = {params["soft"]: list(path.values())[-1]}
        out["als"] = {(k, l): fa}
        if return_state:
            return out, {"hard": Lh, "soft": Ls, "als": UV}
    return out
