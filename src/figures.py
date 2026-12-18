"""Figures for the README, from results/results_main.json and results/fits_main.pkl."""
import json, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from shapely.geometry import shape

BLUE, ORANGE, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
RED = "#ec4647"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRAY, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlelocation": "left",
                     "figure.dpi": 150, "savefig.bbox": "tight"})
NAMES = {"did": "Diff-in-diff baseline", "rank1": "Rank-1 baseline", "hard": "Hard-impute",
         "soft": "Soft-impute (MC-NNM)", "als": "ALS"}

res = json.load(open("results/results_main.json"))
F = pickle.load(open("results/fits_main.pkl", "rb"))
Y, meta, kind, origins = F["Y"], F["meta"], F["kind"], F["origins"]
treated = kind == "treated"
BEST = min(res["tuning"], key=lambda r: r["rmse"] if r["method"] not in ("did", "rank1") else 9)["method"]
WEEKDAY = np.array([b.startswith("wkday") for b in meta["band"]])

def monthly_daily(M):
    """Average daily trips into the zone per month: weekday bands x 5/7 + weekend bands x 2/7."""
    T = np.expm1(M[treated]); out = []
    for y, m in sorted(set(zip(meta["year"], meta["month"]))):
        c = (meta["year"] == y) & (meta["month"] == m)
        out.append(((y, m), (np.nansum(T[:, c & WEEKDAY]) * 5 + np.nansum(T[:, c & ~WEEKDAY]) * 2) / 7))
    return pd.Series(dict(out))

def fig1():
    obs = monthly_daily(Y); cf = monthly_daily(F["L"][BEST]); ho = monthly_daily(F["holdout_pred"][BEST])
    x = lambda s: [pd.Timestamp(y, m, 15) for y, m in s.index]
    post = [k for k in obs.index if k[0] == 2025]; hold = [k for k in obs.index if k[0] == 2024 and k[1] >= 7]
    lo, hi = np.percentile(res["placebo_space"][BEST], [2.5, 97.5])
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(x(cf[post]), cf[post] * (1 + lo), cf[post] * (1 + hi), color=ORANGE, alpha=0.15, lw=0,
                    label="95% range of placebo estimates")
    ax.plot(x(obs), obs.values, color=BLUE, lw=2, marker="o", ms=4, label="Observed")
    ax.plot(x(ho[hold]), ho[hold], color=ORANGE, lw=2, ls="--", label=f"Predicted on the 2024 hold-out ({NAMES[BEST]})")
    ax.plot(x(cf[post]), cf[post], color=ORANGE, lw=2, label=f"No-toll counterfactual ({NAMES[BEST]})")
    ax.axvline(pd.Timestamp(2025, 1, 5), color=INK2, lw=1)
    ax.text(pd.Timestamp(2025, 1, 12), ax.get_ylim()[1], "Toll starts\nJan 5, 2025", va="top", color=INK2, fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e6:.2f}M"))
    eff = res["effect"][BEST]
    ax.set_title(f"Trips into the zone from outside it: observed vs no-toll prediction\n"
                 f"2025 estimate {eff:+.1%}, but the method shows +3% to +6% on fake 2024 start dates")
    ax.set_ylabel("Average daily trips")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.savefig("figures/fig1_observed_vs_counterfactual.png"); plt.close(fig)

def fig2():
    curves = F["curves"]; tun = {r["method"]: r for r in res["tuning"]}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    ks = sorted(int(k) for k in curves["hard"]); ax.plot(ks, [curves["hard"][str(k)][0] for k in ks], color=BLUE,
                                                         lw=2, marker="o", ms=5, label="Hard-impute")
    als = {}
    for key, (rmse, _) in curves["als"].items():
        k = int(key.strip("()").split(",")[0]); als[k] = min(als.get(k, 9), rmse)
    ax.plot(sorted(als), [als[k] for k in sorted(als)], color="#00b894", lw=2, marker="s", ms=5,
            label="ALS (best λ per k)")
    for m, ls in [("did", "-"), ("rank1", ":")]:
        ax.axhline(tun[m]["rmse"], color=GRAY, ls=ls, lw=1.5)
        ax.text(12, tun[m]["rmse"] + 0.005, NAMES[m], ha="right", va="bottom", color=INK2, fontsize=8.5)
    ax.set_ylim(0.2, 0.75)
    ax.annotate("hard-impute becomes\nunstable for k ≥ 4", xy=(4.6, 0.72), xytext=(6.3, 0.39), color=INK2, fontsize=8.5,
                arrowprops=dict(arrowstyle="->", color=GRAY))
    ax.set_xlabel("Rank k"); ax.set_ylabel("Hold-out RMSE (log trips)"); ax.set_title("Error vs rank")
    ax.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.56))
    ax = axes[1]
    lam = sorted(float(k) for k in curves["soft"])
    ax.plot(lam, [curves["soft"][str(l)][0] for l in lam], color=ORANGE,
            lw=2, marker="o", ms=5, label="Soft-impute")
    for m, ls in [("did", "-"), ("rank1", ":")]:
        ax.axhline(tun[m]["rmse"], color=GRAY, ls=ls, lw=1.5)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(axes[0].get_ylim())
    ax.set_xlabel("λ / largest singular value (less shrinkage →)"); ax.set_title("Error vs shrinkage")
    ax = axes[2]
    obsmask = ~np.isnan(Y); Z = np.where(obsmask, Y, 0)
    Zc = Z - np.nanmean(np.where(obsmask, Y, np.nan), axis=1, keepdims=True)
    full_cols = obsmask.all(0); s = np.linalg.svd(Zc[:, full_cols] * 1.0, compute_uv=False)
    share = s ** 2 / (s ** 2).sum()
    ax.bar(np.arange(1, 21), share[:20] * 100, color=BLUE, width=0.7)
    ax.set_xlabel("Component"); ax.set_ylabel("% of variance (row-centered)")
    ax.set_title("Singular-value spectrum"); ax.set_xticks([1, 5, 10, 15, 20])
    fig.suptitle("Model comparison on the hidden July–December 2024 block (treated rows, true effect = 0)",
                 x=0.01, ha="left", fontweight="bold", y=1.03)
    fig.savefig("figures/fig2_model_comparison.png"); plt.close(fig)

def fig3():
    cx = pd.read_csv("data/processed/complexes.csv", dtype={"complex_id": str}).set_index("complex_id")
    eff = pd.Series(F["by_origin"][BEST]); trips = np.expm1(Y[treated]); vol = pd.Series(
        np.nanmean(trips, axis=1), index=origins[treated])
    df = pd.DataFrame({"eff": eff, "vol": vol}).join(cx[["lat", "lon", "name"]])
    zone = max((shape(r["polygon"]) for r in json.load(open("data/raw/crz_geofence.json"))), key=lambda g: g.area)
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
    lim = np.nanpercentile(np.abs(df.eff), 95)
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    inside = cx[cx.in_crz]
    ax.scatter(inside.lon, inside.lat, s=6, color=GRAY, zorder=2, label="Stations inside the zone")
    xs, ys = zone.exterior.xy; ax.fill(xs, ys, color="#efefef", zorder=1); ax.plot(xs, ys, color=GRAY, lw=1, zorder=1)
    sc = ax.scatter(df.lon, df.lat, c=df.eff, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                    s=12 + 160 * np.sqrt(df.vol / df.vol.max()), edgecolor="white", linewidth=0.6, zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("Estimated change in trips to the zone, 2025"); cb.ax.yaxis.set_major_formatter(
        matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_aspect(1 / np.cos(np.radians(40.7))); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"Where the change comes from: origin stations ({NAMES[BEST]})")
    ax.text(0.01, 0.01, "Dot size = trips into the zone. Blue = more trips than predicted, red = fewer.",
            transform=ax.transAxes, color=INK2, fontsize=8.5)
    fig.savefig("figures/fig3_map_by_origin.png"); plt.close(fig)

def fig4():
    """Validation: placebo estimates vs the real estimate, for every method."""
    ms = ["did", "hard", "soft", "als"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, m in enumerate(ms):
        sp = np.array(res["placebo_space"][m]); tp = np.array(list(res["placebo_time"][m].values()))
        jitter = np.random.default_rng(i).uniform(-0.12, 0.12, len(sp))
        ax.scatter(sp, i + 0.18 + jitter, s=8, color=GRAY, alpha=0.5, lw=0, label="Placebo in space (200)" if i == 0 else None)
        ax.scatter(tp, np.full(len(tp), i - 0.2), s=26, color=ORANGE, marker="D", lw=0,
                   label="Placebo in time (12 start months)" if i == 0 else None)
        ax.scatter([res["effect"][m]], [i], s=90, color=BLUE, marker="|", lw=3, label="Real 2025 estimate" if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_xlim(-0.1, 0.1); ax.set_xticks(np.arange(-0.1, 0.101, 0.02))
    off = sum(np.sum(np.array(res["placebo_space"][m]) < -0.1) for m in ms)
    note = f"  ({off} hard-impute placebo fits that diverged fall off the left edge)" if off else ""
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAMES[m] for m in ms]); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Estimated % change in trips into the zone" + note)
    ax.set_title("Real 2025 estimates vs placebo estimates (fake treated flows, fake start months)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.savefig("figures/fig4_placebo_tests.png"); plt.close(fig)

if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); print("figures written; best method:", BEST)
