"""Turn the aggregated OD files into the N x T matrix described in the proposal.
Rows: for each origin station outside the CRZ, a treated row (-> CRZ) and a control row (-> outside Manhattan).
Columns: month x 8 toll-schedule bands (2023-01 .. 2025-12) = 288.
Cells: log(1 + average daily trips). Cells for months where an origin had no recorded trips (closures) are missing."""
import os
for _d in ("data/raw", "data/processed", "results", "figures"):
    os.makedirs(_d, exist_ok=True)
import glob, numpy as np, pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
# Toll peak: weekdays 5am-9pm, weekends 9am-9pm (MTA). Sub-bands within weekday peak follow commuting patterns.
def band(daytype, h):
    if daytype == "weekday":
        if h >= 21 or h < 5: return "wkday_overnight"
        if h < 10: return "wkday_am_peak"
        if h < 16: return "wkday_midday"
        if h < 19: return "wkday_pm_peak"
        return "wkday_evening"
    if h >= 21 or h < 9: return "wkend_overnight"
    if h < 17: return "wkend_day"
    return "wkend_evening"

BANDS = ["wkday_overnight", "wkday_am_peak", "wkday_midday", "wkday_pm_peak", "wkday_evening",
         "wkend_overnight", "wkend_day", "wkend_evening"]
PEAK = {b: (b not in ("wkday_overnight", "wkend_overnight")) for b in BANDS}

def load(group):
    groups_ = group.split("+")   # "a+b" adds the trips of two destination groups
    df = pd.concat(pd.read_csv(f, dtype={"origin": str}) for g in groups_
                   for f in sorted(glob.glob(f"data/raw/od_*_{g}_*.csv")))
    df = df.groupby(["year", "month", "origin", "day_of_week", "hour"], as_index=False).trips.sum()
    df["daytype"] = np.where(df.day_of_week.isin(WEEKDAYS), "weekday", "weekend")
    df["band"] = [band(d, h) for d, h in zip(df.daytype, df.hour)]
    # sum hours within a band for each day of week -> trips per day in that band; then average over days of the type
    per_dow = df.groupby(["origin", "year", "month", "day_of_week", "band"]).trips.sum().reset_index()
    out = per_dow.groupby(["origin", "year", "month", "band"]).trips.mean().reset_index()
    return out

def build(control_group="outside_manhattan"):
    cols = pd.MultiIndex.from_product([[2023, 2024, 2025], range(1, 13), BANDS], names=["year", "month", "band"])
    mats, rows = [], []
    for kind, group in [("treated", "crz"), ("control", control_group)]:
        d = load(group).pivot_table(index="origin", columns=["year", "month", "band"], values="trips")
        d = d.reindex(columns=cols)
        d.index = pd.MultiIndex.from_product([[kind], d.index], names=["kind", "origin"])
        mats.append(d)
    Y = pd.concat(mats)
    # an origin with no trips at all in a month (station closed) -> missing, not zero
    total = Y.T.groupby(level=["year", "month"]).sum(min_count=1).T
    closed = (total.isna()) | (total <= 0)
    for (yr, mo) in total.columns:
        Y.loc[closed[(yr, mo)], (yr, mo)] = np.nan
    # keep origins that have both a treated and a control row
    both = set(Y.loc["treated"].index) & set(Y.loc["control"].index)
    Y = Y[Y.index.get_level_values("origin").isin(both)]
    # drop origins missing in more than half the columns (Tompkinsville, Staten Island transfer point)
    mostly_missing = Y.isna().mean(axis=1)
    bad = set(mostly_missing[mostly_missing > 0.5].index.get_level_values("origin"))
    Y = Y[~Y.index.get_level_values("origin").isin(bad)]
    return np.log1p(Y), Y

if __name__ == "__main__":
    # main: controls = trips to stations outside Manhattan (as in the proposal)
    # plusuptown: controls also include trips to Manhattan stations north of the zone (robustness)
    # uptown: controls = only trips to Manhattan north of the zone (extra check)
    for cg, tag in [("outside_manhattan", "main"), ("outside_manhattan+uptown_manhattan", "plusuptown"),
                    ("uptown_manhattan", "uptown")]:
        L, raw = build(cg)
        L.to_pickle(f"data/processed/Y_{tag}.pkl"); raw.to_pickle(f"data/processed/trips_{tag}.pkl")
        print(tag, L.shape, "missing cells:", int(L.isna().sum().sum()))
