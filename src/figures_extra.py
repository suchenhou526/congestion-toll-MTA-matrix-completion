"""Descriptive figures (observed data, no model): how trips changed from 2024 to 2025 by hour of day, day of week,
day of year, and station. Each compares trips into the zone with trips that never enter it (the control flows).
Both years use February-December, since the toll began on January 5, 2025."""
import glob, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from shapely.geometry import shape
from figures import BLUE, ORANGE, GRAY, INK, INK2, GRID, RED

MONTHS = range(2, 13)
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
GREEN = "#00b894"

def od(group):
    df = pd.concat(pd.read_csv(f, dtype={"origin": str}) for f in glob.glob(f"data/raw/od_*_{group}_*.csv"))
    return df[df.month.isin(MONTHS) & df.year.isin([2024, 2025])]

def pct(a):  # 2025 vs 2024
    return a[2025] / a[2024] - 1

def shade_overnight(ax, weekend):
    end = 9 if weekend else 5
    for lo, hi in [(-0.5, end - 0.5), (20.5, 23.5)]:
        ax.axvspan(lo, hi, color="#efefef", lw=0, zorder=0)
    ax.text(0, ax.get_ylim()[1], " overnight toll\n ($2.25)", va="top", fontsize=8, color=INK2)

def fig5_hour(t, c):
    wk = lambda d: np.where(d.day_of_week.isin(DAYS[:5]), "weekday", "weekend")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, dt in zip(axes, ["weekday", "weekend"]):
        for d, col, name in [(t, BLUE, "Trips into the zone"), (c, GREEN, "Trips that never enter the zone (controls)")]:
            d = d[wk(d) == dt]
            s = pct(d.groupby(["year", "hour"]).trips.sum().unstack(0))
            ax.plot(s.index, s.values, color=col, lw=2, marker="o", ms=4, label=name)
        ax.axhline(0, color=INK2, lw=1)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
        ax.set_xticks(range(0, 24, 3)); ax.set_xticklabels([f"{h}:00" for h in range(0, 24, 3)])
        ax.set_xlabel("Hour of day (trip start)"); ax.set_title(dt.capitalize() + "s")
    lo = min(a.get_ylim()[0] for a in axes); hi = max(a.get_ylim()[1] for a in axes)
    for ax, dt in zip(axes, ["weekday", "weekend"]):
        ax.set_ylim(lo, hi); shade_overnight(ax, dt == "weekend")
    axes[0].set_ylabel("Change in trips, 2025 vs 2024 (Feb–Dec)")
    axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.suptitle("Change in subway trips by hour of day: zone-bound trips grew a bit less than the controls at most hours",
                 x=0.01, ha="left", fontweight="bold", y=1.02)
    fig.savefig("figures/fig5_change_by_hour.png"); plt.close(fig)

def fig6_dow(t, c):
    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.arange(7); w = 0.38
    for i, (d, col, name) in enumerate([(t, BLUE, "Trips into the zone"),
                                         (c, GREEN, "Trips that never enter the zone (controls)")]):
        s = pct(d.groupby(["year", "day_of_week"]).trips.sum().unstack(0)).reindex(DAYS)
        b = ax.bar(x + (i - 0.5) * w, s.values, width=w - 0.03, color=col, label=name)
        for xi, v in zip(x + (i - 0.5) * w, s.values):
            ax.text(xi, v + 0.002, f"{v:+.0%}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, lw=1); ax.grid(axis="x", visible=False)
    ax.set_xticks(x); ax.set_xticklabels([d[:3] for d in DAYS])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Change, 2025 vs 2024 (Feb–Dec)")
    ax.set_title("Change in subway trips by day of week")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.savefig("figures/fig6_change_by_day_of_week.png"); plt.close(fig)

def fig7_doy():
    d = pd.concat(pd.read_csv(f) for f in glob.glob("data/raw/daily_*.csv"))
    d["day"] = pd.to_datetime(d.day); d = d.pivot_table(index="day", columns="zone", values="entries").sort_index()
    d = d.asfreq("D")
    roll = d.rolling(7, center=True).mean()
    yoy = roll / roll.shift(364) - 1          # 364 days = 52 weeks, so weekdays line up
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=False, gridspec_kw={"height_ratios": [1, 1]})
    ax = axes[0]
    for yr, col, ls in [(2024, GRAY, "-"), (2025, BLUE, "-")]:
        s = roll.loc[str(yr), "inside"]
        ax.plot(s.index.dayofyear, s.values / 1e6, color=col, lw=2, ls=ls, label=str(yr))
    ax.axvline(5, color=INK2, lw=1); ax.text(7, ax.get_ylim()[1], "Toll starts Jan 5", va="top", fontsize=8.5, color=INK2)
    ax.set_ylabel("Entries per day (millions)"); ax.set_title("Daily entries at stations inside the zone (7-day average)")
    ax.legend(frameon=False, fontsize=8.5, loc="lower center", ncol=2)
    ax.set_xlim(1, 366); ax.set_xticks([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335])
    ax.set_xticklabels(["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"])
    ax = axes[1]
    s = yoy.loc["2025"]
    ax.plot(s.index.dayofyear, s["inside"], color=BLUE, lw=2, label="Stations inside the zone")
    ax.plot(s.index.dayofyear, s["outside"], color=GREEN, lw=2, label="Stations outside the zone")
    ax.axhline(0, color=INK2, lw=1); ax.axvline(5, color=INK2, lw=1)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(-0.25, 0.3)
    ax.set_xlim(axes[0].get_xlim()); ax.set_xticks(axes[0].get_xticks()); ax.set_xticklabels(axes[0].get_xticklabels())
    ax.set_ylabel("Change vs same weekday in 2024"); ax.set_title("Year-over-year change in daily entries, 2025")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right", ncol=2)
    ax.text(0.01, 0.02, "Spikes are holidays that fall on different dates in the two years (e.g. Easter, Thanksgiving week).",
            transform=ax.transAxes, fontsize=8, color=INK2)
    fig.tight_layout()
    fig.savefig("figures/fig7_daily_entries_day_of_year.png"); plt.close(fig)
    return yoy

def fig8_map(t, c):
    cx = pd.read_csv("data/processed/complexes.csv", dtype={"complex_id": str}).set_index("complex_id")
    zone = max((shape(r["polygon"]) for r in json.load(open("data/raw/crz_geofence.json"))), key=lambda g: g.area)
    base = pct(c.groupby("year").trips.sum())                    # citywide change in control flows
    orig = pct(t.groupby(["year", "origin"]).trips.sum().unstack(0))
    ovol = t[t.year == 2024].groupby("origin").trips.sum()
    dd = pd.concat(pd.read_csv(f, dtype={"dest": str}) for f in glob.glob("data/raw/oddest_*.csv"))
    dd = dd[dd.month.isin(MONTHS) & dd.year.isin([2024, 2025])]
    dest = pct(dd.groupby(["year", "dest"]).trips.sum().unstack(0)); dvol = dd[dd.year == 2024].groupby("dest").trips.sum()
    cmap = LinearSegmentedColormap.from_list("div", [RED, "#efefef", BLUE])
    norm = TwoSlopeNorm(base, base - 0.15, base + 0.15)
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5), gridspec_kw={"width_ratios": [1.15, 1]})
    for ax, s, vol, title, zoom in [
            (axes[0], orig, ovol, "Origin stations: change in trips into the zone", False),
            (axes[1], dest, dvol, "Stations inside the zone: change in arrivals from outside it", True)]:
        df = pd.DataFrame({"chg": s, "vol": vol}).join(cx[["lat", "lon", "name"]]).dropna()
        xs, ys = zone.exterior.xy
        ax.fill(xs, ys, color="#f6f6f6", zorder=0); ax.plot(xs, ys, color=GRAY, lw=1, zorder=1)
        sc = ax.scatter(df.lon, df.lat, c=df.chg.clip(base - 0.15, base + 0.15), cmap=cmap, norm=norm,
                        s=(12 if not zoom else 25) + (170 if not zoom else 420) * np.sqrt(df.vol / df.vol.max()),
                        edgecolor="white", linewidth=0.6, zorder=3)
        if not zoom:
            inside = cx[cx.in_crz]; ax.scatter(inside.lon, inside.lat, s=5, color=GRAY, zorder=2)
        else:
            ax.set_xlim(zone.bounds[0] - 0.004, zone.bounds[2] + 0.004); ax.set_ylim(zone.bounds[1] - 0.003, zone.bounds[3] + 0.003)
            for _, r in df.nlargest(6, "vol").iterrows():
                ax.annotate(f"{r['name']} {r.chg:+.0%}", (r.lon, r.lat), xytext=(8, 0), textcoords="offset points",
                            fontsize=7.5, color=INK, va="center")
        ax.set_aspect(1 / np.cos(np.radians(40.7))); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values(): sp.set_visible(False)
        ax.set_title(title)
    cb = fig.colorbar(sc, ax=axes, shrink=0.55, pad=0.01)
    cb.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    cb.set_label("Change in trips, 2025 vs 2024 (Feb–Dec)")
    cb.ax.axhline(base, color=INK, lw=1.5)
    fig.text(0.01, 0.03, f"Color is centered on {base:+.1%}, the citywide change in trips that never enter the zone: "
             "white = same growth as those trips, blue = grew more, red = grew less. Dot size = 2024 trips. "
             "Observed data, no model.\nThe red stations in the far southeast are the Rockaways, where the A train was shut for repairs "
             "Jan–May 2025.", fontsize=8.5, color=INK2)
    fig.suptitle("Where trips into the zone changed after the toll", x=0.01, ha="left", fontweight="bold", y=0.97)
    fig.savefig("figures/fig8_map_change_2025_vs_2024.png"); plt.close(fig)
    return base, orig, dest

if __name__ == "__main__":
    t, c = od("crz"), od("outside_manhattan")
    print("zone-bound change", pct(t.groupby("year").trips.sum()), "control change", pct(c.groupby("year").trips.sum()))
    fig5_hour(t, c); fig6_dow(t, c); fig7_doy(); fig8_map(t, c); print("extra figures written")
