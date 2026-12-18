"""Optional title-slide figure: the Congestion Relief Zone and subway stations inside / outside it."""
import json, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import shape
from figures import BLUE, GRAY, INK, INK2, ORANGE

cx = pd.read_csv("data/processed/complexes.csv", dtype={"complex_id": str})
zone = max((shape(r["polygon"]) for r in json.load(open("data/raw/crz_geofence.json"))), key=lambda g: g.area)
fig, ax = plt.subplots(figsize=(5.2, 6.2))
xs, ys = zone.exterior.xy
ax.fill(xs, ys, color=ORANGE, alpha=0.18, zorder=1); ax.plot(xs, ys, color=ORANGE, lw=1.5, zorder=2)
out = cx[~cx.in_crz]; ins = cx[cx.in_crz]
ax.scatter(out.lon, out.lat, s=7, color=GRAY, zorder=3, label="Stations outside the zone")
ax.scatter(ins.lon, ins.lat, s=12, color=ORANGE, edgecolor="white", linewidth=0.4, zorder=4,
           label=f"Stations inside the zone ({len(ins)})")
ax.set_xlim(-74.06, -73.74); ax.set_ylim(40.56, 40.91)
ax.set_aspect(1 / np.cos(np.radians(40.7))); ax.grid(False); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
ax.annotate("Congestion Relief Zone\n(Manhattan at or below 60th St)", xy=(-74.012, 40.745), xytext=(-74.058, 40.865),
            fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK2),
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=6)
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.savefig("figures/fig_zone_map.png"); plt.close(fig)
print("saved")
