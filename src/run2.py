"""2x3 design (professor's structure). Columns = pre-toll slots | post slots WITH a toll at the destination |
the same post slots WITHOUT a toll at the destination. Treated rows (origin -> zone) are observed in the
'toll' block and missing in the 'no-toll' block; control rows (origin -> outside Manhattan) the reverse.
ATT = treated rows: observed 'toll' block vs predicted 'no-toll' block. ATC (by-product): control rows:
predicted 'toll' block vs observed 'no-toll' block.
Usage: python src/run2.py <tag> <n_space>   (n_space = 0: tuning + estimates only)"""
import json, pickle, sys, numpy as np
from analysis import load, fit_all, errors

METHODS = ["did", "rank1", "hard", "soft", "als"]
rng = np.random.default_rng(2026)


def structure(Y, meta, treated, post):
    """Build the 2x3 matrix from an N x T matrix: pre columns, then post columns twice."""
    pre = ~post
    Ypost = Y[:, post]
    toll = np.where(treated[:, None], Ypost, np.nan)       # observed only for treated rows
    notoll = np.where(treated[:, None], np.nan, Ypost)     # observed only for untreated rows
    Y3 = np.hstack([Y[:, pre], toll, notoll])
    npre, npost = pre.sum(), post.sum()
    status = np.array(["pre"] * npre + ["toll"] * npost + ["notoll"] * npost)
    m3 = {k: np.concatenate([v[pre], v[post], v[post]]) for k, v in meta.items()}
    m3["status"] = status
    return Y3, m3


def att(Y3, L, m3, rows):
    """% change: observed trips in the 'toll' block / predicted trips in the 'no-toll' block - 1."""
    t, n = m3["status"] == "toll", m3["status"] == "notoll"
    obs = np.expm1(Y3[np.ix_(rows, t)]); pred = np.expm1(L[np.ix_(rows, n)])
    ok = ~np.isnan(obs)
    return obs[ok].sum() / pred[ok].sum() - 1


def atc(Y3, L, m3, rows):
    """By-product: predicted trips in the 'toll' block / observed trips in the 'no-toll' block - 1."""
    t, n = m3["status"] == "toll", m3["status"] == "notoll"
    pred = np.expm1(L[np.ix_(rows, t)]); obs = np.expm1(Y3[np.ix_(rows, n)])
    ok = ~np.isnan(obs)
    return pred[ok].sum() / obs[ok].sum() - 1


def total_err(Y, L, rows, cols):
    m = rows[:, None] & cols[None, :] & ~np.isnan(Y)
    return np.expm1(Y[m]).sum() / np.expm1(L[m]).sum() - 1


def fit(Y3, m3, obs, params=None, warm=None, return_state=False):
    allrows = np.ones(Y3.shape[0], bool)   # DiD: reference rows = whichever rows are observed in that column
    return fit_all(Y3, obs, m3, allrows, params=params, warm=warm, return_state=return_state)


def main(tag="main", n_space=200):
    Ylog, trips, meta, kind = load(tag)
    Y = Ylog.values.astype(float)
    treated, control = kind == "treated", kind == "control"
    post = meta["year"] == 2025
    Y3, m3 = structure(Y, meta, treated, post)
    base_obs = ~np.isnan(Y3)
    print(tag, "2x3 matrix", Y3.shape, flush=True)

    # --- tuning on the treated rows, Jul-Dec 2024 (pre block), true effect 0
    hold_cols = (m3["status"] == "pre") & (m3["year"] == 2024) & (m3["month"] >= 7)
    hold = base_obs & treated[:, None] & hold_cols[None, :]
    fits = fit(Y3, m3, base_obs & ~hold)
    table, best, curves = [], {}, {}
    for m, d in fits.items():
        curves[m] = {str(s): errors(Y3, L, hold) for s, L in d.items()}
        s_best = min(d, key=lambda s: np.nan_to_num(errors(Y3, d[s], hold)[0], nan=np.inf))
        best[m] = s_best
        rmse, me = errors(Y3, d[s_best], hold)
        table.append(dict(method=m, setting=str(s_best), rmse=rmse, mean_error=me,
                          total_err=total_err(Y3, d[s_best], treated, hold_cols)))
    holdout_pred = {m: fits[m][best[m]] for m in METHODS}
    params = {"hard": best["hard"], "soft": best["soft"], "als": best["als"]}
    for r in table: print(r, flush=True)

    # --- main estimate
    fm, state = fit(Y3, m3, base_obs, params=params, return_state=True)
    L = {m: list(fm[m].values())[0] for m in METHODS}
    effect = {m: att(Y3, L[m], m3, treated) for m in METHODS}
    effect_atc = {m: atc(Y3, L[m], m3, control) for m in METHODS}
    n = m3["status"] == "notoll"
    by_band = {m: {b: att(Y3, L[m], {**m3, "status": np.where(m3["band"] == b, m3["status"], "x")}, treated)
                   for b in np.unique(meta["band"])} for m in METHODS}
    origins = Ylog.index.get_level_values("origin").values
    by_origin = {m: {o: att(Y3, L[m], m3, treated & (origins == o)) for o in origins[treated]} for m in METHODS}
    print("ATT", effect, "\nATC", effect_atc, flush=True)

    res = dict(tag=tag, design="2x3", shape=list(Y3.shape), params={k: str(v) for k, v in params.items()},
               tuning=table, effect=effect, effect_atc=effect_atc, by_band=by_band)
    placebo_time, placebo_space = {m: {} for m in METHODS}, {m: [] for m in METHODS}

    if n_space >= 0:
        # --- placebo in time: 2023-24 only; pretend the toll began in month s of 2024
        pre = meta["year"] <= 2024
        msub = {k: v[pre] for k, v in meta.items()}
        for s in range(1, 13):
            fpost = (msub["year"] == 2024) & (msub["month"] >= s)
            Yp, mp = structure(Y[:, pre], msub, treated, fpost)
            fp = fit(Yp, mp, ~np.isnan(Yp), params=params)
            for m in METHODS:
                placebo_time[m][s] = att(Yp, list(fp[m].values())[0], mp, treated)
        print("placebo time", placebo_time, flush=True)
        res.update(placebo_time=placebo_time)
    if n_space > 0:

        # --- placebo in space: 20% of control rows relabelled treated (their 2025 data moves to the toll block)
        ctrl = np.where(control)[0]; k = int(round(0.2 * len(ctrl)))
        for d in range(n_space):
            fake = np.zeros(len(kind), bool); fake[rng.choice(ctrl, k, replace=False)] = True
            Yp, mp = structure(Y, meta, treated | fake, post)
            fp = fit(Yp, mp, ~np.isnan(Yp), params=params, warm=state)
            for m in METHODS:
                placebo_space[m].append(att(Yp, list(fp[m].values())[0], mp, fake))
            if d % 20 == 0: print("space draw", d, flush=True)
        res.update(placebo_space=placebo_space)

    json.dump(res, open(f"results/results2_{tag}.json", "w"), indent=1, default=float)
    pickle.dump(dict(L=L, holdout_pred=holdout_pred, curves=curves, by_origin=by_origin, Y3=Y3, m3=m3,
                     kind=kind, origins=origins, best=best, hold_cols=hold_cols, state=state, params=params),
                open(f"results/fits2_{tag}.pkl", "wb"))
    print("DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "main", int(sys.argv[2]) if len(sys.argv) > 2 else 200)
