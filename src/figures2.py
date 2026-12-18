"""Figures for the 2x3 design (results2_main.json / fits2_main.pkl). Saved with a _2x3 suffix."""
import json, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from shapely.geometry import shape
from figures import BLUE, ORANGE, GRAY, INK, INK2, RED, NAMES

res = json.load(open("results/results2_main.json"))
F = pickle.load(open("results/fits2_main.pkl", "rb"))
Y3, m3, kind = F["Y3"], F["m3"], F["kind"]
treated = kind == "treated"
st = m3["status"]
BEST = min((r for r in res["tuning"] if r["method"] in ("hard", "soft", "als")), key=lambda r: r["rmse"])["method"]
GREEN = "#00b894"
WEEKDAY = np.array([b.startswith("wkday") for b in m3["band"]])


def monthly(M, cols):
    """Average daily trips into the zone per month over the given columns (weekday x5/7 + weekend x2/7)."""
    T = np.expm1(M[treated]); out = {}
    for y, mo in sorted(set(zip(m3["year"][cols], m3["month"][cols]))):
        c = cols & (m3["year"] == y) & (m3["month"] == mo)
        out[(y, mo)] = (np.nansum(T[:, c & WEEKDAY]) * 5 + np.nansum(T[:, c & ~WEEKDAY]) * 2) / 7
    return pd.Series(out)


def fig0():
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.1, 1.2]})
    ax = axes[0]; ax.set_xlim(0, 12); ax.set_ylim(0, 10); ax.axis("off")
    cols = [(0.9, 3.6, "2023–2024\n(before toll)"), (4.5, 3.4, "2025\ntoll at destination"),
            (7.9, 3.4, "2025\nno toll at destination")]
    rows = [(5.0, 3.8, "Treated\norigin → zone"), (1.0, 3.8, "Control\norigin → outside\nManhattan")]
    cells = {(0, 0): ("observed", BLUE, 0.20), (0, 1): ("observed\n(what happened)", BLUE, 0.40),
             (0, 2): ("?  predict\nno-toll world", ORANGE, 0.85), (1, 0): ("observed", BLUE, 0.20),
             (1, 1): ("?  predict\n(by-product)", ORANGE, 0.35), (1, 2): ("observed\n(what happened)", BLUE, 0.40)}
    for (r, c), (txt, colr, a) in cells.items():
        x, w, _ = cols[c]; y, h, _ = rows[r]
        ax.add_patch(Rectangle((x, y), w, h, facecolor=colr, alpha=a, edgecolor="white", lw=3))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=9.5,
                color="white" if a > 0.8 else INK, fontweight="bold" if a > 0.8 else "normal")
    for x, w, lab in cols: ax.text(x + w / 2, 9.25, lab, ha="center", va="center", color=INK2, fontsize=9.5)
    for y, h, lab in rows: ax.text(0.75, y + h / 2, lab, ha="right", va="center", color=INK2, fontsize=9.5)
    ax.annotate("", xy=(7.85, 6.9), xytext=(7.95, 6.9))
    ax.text(6.3, 0.35, "Policy effect = treated row: observed (toll) − predicted (no toll)", ha="center",
            fontsize=10, color=INK)
    ax.set_title("Which part of the matrix we approximate (2 × 3)", loc="left", x=-0.1)
    ax = axes[1]
    order = np.r_[np.where(treated)[0][np.argsort(-np.nanmean(Y3[treated], 1))],
                  np.where(~treated)[0][np.argsort(-np.nanmean(Y3[~treated], 1))]]
    Z = np.ma.masked_invalid(Y3[order])
    cmap = plt.get_cmap("Greys").copy(); cmap.set_bad("#f3d3c3")
    im = ax.imshow(Z, aspect="auto", cmap=cmap, interpolation="nearest")
    n_tr = treated.sum(); npre = (st == "pre").sum(); npost = (st == "toll").sum()
    for x0 in (npre, npre + npost): ax.axvline(x0 - 0.5, color=ORANGE, lw=2)
    ax.axhline(n_tr - 0.5, color=ORANGE, lw=2)
    ax.text(npre + npost * 1.5, n_tr / 2, "?", ha="center", va="center", fontsize=26, color=ORANGE, fontweight="bold")
    ax.text(npre + npost * 0.5, n_tr * 1.5, "?", ha="center", va="center", fontsize=26, color=ORANGE, fontweight="bold")
    ax.set_xticks([npre / 2, npre + npost / 2, npre + 1.5 * npost])
    ax.set_xticklabels(["2023–24", "2025, toll", "2025, no toll"])
    ax.set_yticks([n_tr / 2, n_tr * 1.5]); ax.set_yticklabels(["treated", "control"]); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01); cb.set_label("log(1 + average daily trips)")
    ax.set_title(f"The real matrix: {Y3.shape[0]} flows × {Y3.shape[1]} columns (light orange = missing)", loc="left")
    fig.tight_layout(); fig.savefig("figures/fig0_matrix_blocks_2x3.png"); plt.close(fig)


def fig1():
    pre, toll, notoll = st == "pre", st == "toll", st == "notoll"
    obs = pd.concat([monthly(Y3, pre), monthly(Y3, toll)])
    cf = monthly(F["L"][BEST], notoll)
    hold = F["hold_cols"]; ho = monthly(F["holdout_pred"][BEST], hold)
    x = lambda s: [pd.Timestamp(y, m, 15) for y, m in s.index]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    if "placebo_space" in res:
        lo, hi = np.percentile(res["placebo_space"][BEST], [2.5, 97.5])
        ax.fill_between(x(cf), cf / (1 + hi), cf / (1 + lo), color=ORANGE, alpha=0.15, lw=0,
                        label="95% range of fake-flow estimates")
    ax.plot(x(obs), obs.values, color=BLUE, lw=2, marker="o", ms=4, label="Observed")
    ax.plot(x(ho), ho.values, color=ORANGE, lw=2, ls="--", label=f"Predicted on the 2024 test block ({NAMES[BEST]})")
    ax.plot(x(cf), cf.values, color=ORANGE, lw=2, label=f"No-toll counterfactual ({NAMES[BEST]})")
    ax.axvline(pd.Timestamp(2025, 1, 5), color=INK2, lw=1)
    ax.text(pd.Timestamp(2025, 1, 12), ax.get_ylim()[1], "Toll starts\nJan 5, 2025", va="top", color=INK2, fontsize=9)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1e6:.2f}M"))
    ax.set_title(f"Trips into the zone: observed vs no-toll prediction, 2×3 design ({res['effect'][BEST]:+.1%} in 2025)")
    ax.set_ylabel("Average daily trips")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=2)
    fig.savefig("figures/fig1_observed_vs_counterfactual_2x3.png"); plt.close(fig)


def fig2():
    curves = F["curves"]; tun = {r["method"]: r for r in res["tuning"]}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    ks = sorted(int(k) for k in curves["hard"])
    ax.plot(ks, [curves["hard"][str(k)][0] for k in ks], color=BLUE, lw=2, marker="o", ms=5, label="Hard-impute")
    als = {}
    for key, (rmse, _) in curves["als"].items():
        k = int(key.strip("()").split(",")[0]); als[k] = min(als.get(k, 9), rmse if rmse == rmse else 9)
    ax.plot(sorted(als), [als[k] for k in sorted(als)], color=GREEN, lw=2, marker="s", ms=5, label="ALS (best λ per k)")
    for m, ls in [("did", "-"), ("rank1", ":")]:
        ax.axhline(tun[m]["rmse"], color=GRAY, ls=ls, lw=1.5)
        ax.text(12, tun[m]["rmse"] + 0.005, NAMES[m], ha="right", va="bottom", color=INK2, fontsize=8.5)
    ax.set_ylim(0.2, 0.75); ax.set_xlabel("Rank k"); ax.set_ylabel("Test-block RMSE (log trips)")
    ax.set_title("Error vs rank"); ax.legend(frameon=False, fontsize=8.5, loc="center right", bbox_to_anchor=(1.0, 0.56))
    ax = axes[1]
    lam = sorted(float(k) for k in curves["soft"])
    ax.plot(lam, [curves["soft"][str(l)][0] for l in lam], color=ORANGE, lw=2, marker="o", ms=5)
    for m, ls in [("did", "-"), ("rank1", ":")]: ax.axhline(tun[m]["rmse"], color=GRAY, ls=ls, lw=1.5)
    ax.set_xscale("log"); ax.invert_xaxis(); ax.set_ylim(axes[0].get_ylim())
    ax.set_xlabel("λ / largest singular value (less shrinkage →)"); ax.set_title("Soft-impute: error vs shrinkage")
    ax = axes[2]
    Z = Y3[:, st == "pre"]; Zc = Z - np.nanmean(Z, axis=1, keepdims=True); full = ~np.isnan(Zc).any(0)
    s = np.linalg.svd(Zc[:, full], compute_uv=False); share = s ** 2 / (s ** 2).sum()
    ax.bar(np.arange(1, 21), share[:20] * 100, color=BLUE, width=0.7)
    ax.set_xlabel("Component"); ax.set_ylabel("% of variance (row-centered)"); ax.set_title("Singular-value spectrum")
    fig.suptitle("Model comparison on the hidden July–December 2024 block, 2×3 design", x=0.01, ha="left",
                 fontweight="bold", y=1.03)
    fig.savefig("figures/fig2_model_comparison_2x3.png"); plt.close(fig)
    return share[0]


def fig3():
    cx = pd.read_csv("data/processed/complexes.csv", dtype={"complex_id": str}).set_index("complex_id")
    eff = pd.Series(F["by_origin"][BEST]); origins = F["origins"]
    vol = pd.Series(np.nanmean(np.expm1(Y3[treated][:, st == "pre"]), axis=1), index=origins[treated])
    df = pd.DataFrame({"eff": eff, "vol": vol}).join(cx[["lat", "lon"]])
    zone = max((shape(r["polygon"]) for r in json.load(open("data/raw/crz_geofence.json"))), key=lambda g: g.area)
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE]); lim = np.nanpercentile(np.abs(df.eff), 95)
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    xs, ys = zone.exterior.xy; ax.fill(xs, ys, color="#efefef", zorder=1); ax.plot(xs, ys, color=GRAY, lw=1, zorder=1)
    ins = cx[cx.in_crz]; ax.scatter(ins.lon, ins.lat, s=6, color=GRAY, zorder=2)
    sc = ax.scatter(df.lon, df.lat, c=df.eff, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim),
                    s=12 + 160 * np.sqrt(df.vol / df.vol.max()), edgecolor="white", linewidth=0.6, zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02); cb.set_label("Estimated change in trips to the zone, 2025")
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_aspect(1 / np.cos(np.radians(40.7))); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    ax.set_title(f"Estimated change by origin station, 2×3 design ({NAMES[BEST]})")
    ax.text(0.01, 0.01, "Dot size = trips into the zone. Blue = more trips than predicted, red = fewer.",
            transform=ax.transAxes, color=INK2, fontsize=8.5)
    fig.savefig("figures/fig3_map_by_origin_2x3.png"); plt.close(fig)


def fig4():
    ms = ["did", "hard", "soft", "als"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, m in enumerate(ms):
        sp = np.array(res["placebo_space"][m]); tp = np.array(list(res["placebo_time"][m].values()))
        j = np.random.default_rng(i).uniform(-0.12, 0.12, len(sp))
        ax.scatter(np.clip(sp, -0.12, 0.12), i + 0.18 + j, s=8, color=GRAY, alpha=0.5, lw=0,
                   label=f"Fake flows ({len(res['placebo_space']['soft'])})" if i == 0 else None)
        ax.scatter(np.clip(tp, -0.12, 0.12), np.full(len(tp), i - 0.2), s=26, color=ORANGE, marker="D", lw=0,
                   label="Fake start dates (12)" if i == 0 else None)
        ax.scatter([res["effect"][m]], [i], s=90, color=BLUE, marker="|", lw=3, label="Real 2025 estimate" if i == 0 else None)
    ax.axvline(0, color=INK2, lw=1); ax.set_xlim(-0.12, 0.12); ax.set_xticks(np.arange(-0.12, 0.121, 0.04))
    ax.set_yticks(range(len(ms))); ax.set_yticklabels([NAMES[m] for m in ms]); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Estimated % change in trips into the zone (values beyond ±12% shown at the edge)")
    ax.set_title("Real 2025 estimates vs placebo estimates, 2×3 design")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.savefig("figures/fig4_placebo_tests_2x3.png"); plt.close(fig)


if __name__ == "__main__":
    fig0(); fig1(); print("first component share", round(fig2(), 3)); fig3()
    if "placebo_time" in res: fig4()
    print("2x3 figures written; best method:", BEST)
