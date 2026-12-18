"""Figure 0: which part of the matrix we approximate. Left: the four-block schematic. Right: the real matrix
(log trips, rows sorted by volume) with the hidden block and the tuning block marked."""
import pickle, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from figures import BLUE, ORANGE, GRAY, INK, INK2

F = pickle.load(open("results/fits_main.pkl", "rb"))
Y, meta, kind = F["Y"], F["meta"], F["kind"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1, 1.25]})

# --- schematic
ax = axes[0]; ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
blocks = [  # x, y, w, h, color, alpha, text
    (0.8, 5.0, 5.6, 3.8, BLUE, 0.18, "Observed\nlearns how each zone-bound\nflow normally behaves"),
    (6.4, 5.0, 3.0, 3.8, ORANGE, 0.85, "HIDDEN\n= what we predict\n(the no-toll world)"),
    (0.8, 1.0, 5.6, 4.0, BLUE, 0.18, "Observed"),
    (6.4, 1.0, 3.0, 4.0, BLUE, 0.40, "Observed\nlearns what 2025 looked\nlike without the toll"),
]
for x, y, w, h, c, a, t in blocks:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=c, alpha=a, edgecolor="white", lw=3))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=9.5,
            color="white" if a > 0.8 else INK, fontweight="bold" if a > 0.8 else "normal")
ax.text(3.6, 9.2, "2023 – 2024  (before toll)", ha="center", color=INK2, fontsize=10)
ax.text(7.9, 9.2, "2025  (toll)", ha="center", color=INK2, fontsize=10)
ax.text(0.6, 6.9, "Treated rows\norigin → zone\n(359)", ha="right", va="center", color=INK2, fontsize=9.5)
ax.text(0.6, 3.0, "Control rows\norigin → outside\nManhattan (359)", ha="right", va="center", color=INK2, fontsize=9.5)
ax.text(5.1, 0.35, "Effect = observed 2025 trips − predicted (orange block)", ha="center", color=INK, fontsize=10)
ax.set_title("Which part of the matrix we approximate", loc="left", x=-0.12)

# --- the real matrix
ax = axes[1]
tr = kind == "treated"
order = np.r_[np.where(tr)[0][np.argsort(-np.nanmean(Y[tr], 1))], np.where(~tr)[0][np.argsort(-np.nanmean(Y[~tr], 1))]]
im = ax.imshow(Y[order], aspect="auto", cmap="Greys", interpolation="nearest")
T = Y.shape[1]; n_tr = tr.sum()
post0 = np.argmax(meta["year"] == 2025); hold0 = np.argmax((meta["year"] == 2024) & (meta["month"] == 7))
ax.add_patch(Rectangle((post0 - 0.5, -0.5), T - post0, n_tr, facecolor=ORANGE, alpha=0.55, edgecolor=ORANGE, lw=2))
ax.add_patch(Rectangle((hold0 - 0.5, -0.5), post0 - hold0, n_tr, fill=False, edgecolor=BLUE, lw=2, ls="--"))
ax.axhline(n_tr - 0.5, color="white", lw=2)
ax.text(post0 + (T - post0) / 2, n_tr / 2, "hidden:\npredict", ha="center", va="center", color="white",
        fontweight="bold", fontsize=10)
ax.text(hold0 + (post0 - hold0) / 2, n_tr * 0.5, "tuning\nhold-out", ha="center", va="center", color=BLUE, fontsize=9,
        fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=2))
ticks = [np.argmax((meta["year"] == y) & (meta["month"] == 1 if y < 2025 else meta["month"] == 2)) for y in (2023, 2024, 2025)]
ax.set_xticks(ticks); ax.set_xticklabels(["Jan 2023", "Jan 2024", "Feb 2025"])
ax.set_yticks([n_tr / 2, n_tr * 1.5]); ax.set_yticklabels(["treated\n(→ zone)", "control\n(→ outside\nManhattan)"])
ax.grid(False)
cb = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.01); cb.set_label("log(1 + average daily trips)")
ax.set_xlabel("Columns: month × 8 time bands (280)")
ax.set_title("The real matrix: 718 flows × 280 time slots", loc="left")
fig.tight_layout()
fig.savefig("figures/fig0_matrix_blocks.png"); plt.close(fig)
print("saved")
