"""Regenerate the paper's figures from the same evidence as Streamlit."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dashboard"))
from evidence import (CITIES, ENSEMBLE, HORIZONS, LGBM_GFS, OBS, PERSIST, ROOT,
                      SEVERE, WB, load_evidence, score, station_interval, subset)

INK, DARK, LIGHT, MUTED = "#111111", "#222222", "#c8c8c8", "#707070"
FIGURES = HERE / "latex/figures"


def summary(d):
    fig, (a, b) = plt.subplots(ncols=2, figsize=(7.10, 2.25), layout="constrained")
    positions = np.arange(3)
    xlabels = ["1 day", "3 days", "7 days"]
    for i, (col, label, color, edge) in enumerate(
            [(WB, "World Bank estimate", DARK, DARK), (OBS, "Ground readings", LIGHT, DARK)]):
        pct = [score(subset(d["city"], h), ENSEMBLE, col).category_pct for h in HORIZONS]
        bars = a.bar(positions + (i - .5)*.35, pct, width=.35, color=color,
                     edgecolor=edge, linewidth=.6, label=label, zorder=3)
        a.bar_label(bars, labels=[f"{v:.1f}" for v in pct], padding=2, fontsize=7.2)
    a.set(xticks=positions, xticklabels=xlabels, ylim=(0, 100), yticks=[0, 25, 50, 75, 100],
          ylabel="Exact category agreement (%)")
    a.set_title("(a) Same forecasts, two references", loc="left", weight="bold", fontsize=9)
    a.legend(loc="upper right", ncol=2, frameon=False, fontsize=7, columnspacing=.8,
             handletextpad=.35, handlelength=1.2, borderaxespad=.5)
    a.grid(axis="y", color="#dcdcdc", linewidth=.65, zorder=0)

    for y, h in zip(positions, HORIZONS, strict=True):
        frame = subset(d["station"], h)
        estimate = score(frame, LGBM_GFS).mae - score(frame, PERSIST).mae
        low, high = station_interval(d, h)
        color = INK if high < 0 else MUTED
        b.hlines(y, low, high, color=color, linewidth=1.4, zorder=3)
        b.vlines([low, high], y-.08, y+.08, color=color, linewidth=1.2, zorder=3)
        b.scatter(estimate, y, color=color, s=28, zorder=4)
    b.axvline(0, color="#666666", ls="--", linewidth=.9, zorder=2)
    b.set(yticks=positions, yticklabels=xlabels, xlim=(-14, 12), xticks=[-12, -8, -4, 0, 4, 8, 12],
          ylim=(2.55, -.55), xlabel="Model minus persistence MAE (µg m⁻³)")
    b.set_title("(b) Station model vs. last reading", loc="left", weight="bold", fontsize=9)
    b.grid(axis="x", color="#dcdcdc", linewidth=.65, zorder=0)
    fig.savefig(FIGURES / "forecast_evidence.pdf")
    plt.close(fig)


def coverage(d):
    study = pd.read_csv(ROOT / "data/processed/punjab_cities_reference.csv")
    selected = study.city.isin(CITIES)
    fig, (a, b) = plt.subplots(ncols=2, figsize=(7.10, 2.60), layout="constrained")
    a.scatter(study.loc[~selected, "longitude"], study.loc[~selected, "latitude"], s=16,
              facecolor="#b5b5b5", edgecolor="white", linewidth=.4, label="Other study cities", zorder=3)
    a.scatter(study.loc[selected, "longitude"], study.loc[selected, "latitude"], s=32,
              facecolor=INK, edgecolor="white", linewidth=.5, label="Ground candidates", zorder=4)
    positions = {"Rawalpindi": (6, -1), "Lahore": (6, -6), "Faisalabad": (0, -11),
                 "Gujranwala": (7, -1), "Sargodha": (-7, -1), "Sialkot": (5, 2), "Multan": (6, -3)}
    for row in study.loc[selected].itertuples():
        dx, dy = positions[row.city]
        a.annotate(row.city, (row.longitude, row.latitude), xytext=(dx, dy), textcoords="offset points",
                   ha="right" if dx < 0 else "left", fontsize=7.0, color=INK)
    a.set(xlim=(70.0, 75.65), ylim=(28.15, 34.16), xticks=np.arange(71, 76), yticks=np.arange(29, 35),
          xlabel="Longitude (°E)", ylabel="Latitude (°N)")
    a.grid(color="#dcdcdc", linewidth=.65, zorder=0)
    a.set_title("(a) Study cities", loc="left", fontsize=9, weight="bold")
    a.legend(loc="lower right", frameon=False, fontsize=7.0, borderaxespad=.5)

    cities = d["station_stats"]["by_horizon"]["1"]["cities"]
    keys = ("2025-10", "2025-11", "2025-12", "2026-01", "2026-02")
    values = np.array([[cities[c]["distinct_targets_by_month"].get(month, 0) for month in keys]
                       for c in CITIES])
    b.imshow(values, cmap="Greys", vmin=0, vmax=34, aspect="auto")
    for (y, x), v in np.ndenumerate(values):
        b.text(x, y, str(v), ha="center", va="center", color="white" if v >= 18 else INK,
               fontsize=8, weight="bold" if v else "regular")
    b.set(xticks=np.arange(5), xticklabels=["Oct", "Nov", "Dec", "Jan", "Feb"],
          yticks=np.arange(len(CITIES)), yticklabels=CITIES,
          xlabel="Target month (October 2025 to February 2026)")
    b.set_xticks(np.arange(4) + .5, minor=True)
    b.set_yticks(np.arange(6) + .5, minor=True)
    b.tick_params(axis="both", which="both", length=0)
    b.grid(which="minor", color="white", linewidth=.65)
    for side in ("left", "bottom"):
        b.spines[side].set_visible(False)
    b.set_title("(b) Days with a next-day station test pair", loc="left", fontsize=9, weight="bold")
    fig.savefig(FIGURES / "study_coverage.pdf")
    plt.close(fig)


def scatter(d):
    sample = subset(d["city"], 1)
    high = np.ceil(sample[[WB, OBS, ENSEMBLE]].to_numpy().max()/50)*50
    fig, axes = plt.subplots(ncols=2, figsize=(3.43, 1.91), sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=4/72, wspace=0.06)
    for a, ref, title in zip(axes, [WB, OBS], ["(a) Modeled", "(b) Measured"], strict=True):
        severe = sample[ref].ge(SEVERE)
        a.plot([0, high], [0, high], ls="--", lw=.65, color="#666666", alpha=.75)
        a.axhline(SEVERE, ls=":", lw=.85, color="#333333")
        a.axvline(SEVERE, ls=":", lw=.85, color="#333333")
        for mask, shade, sz, al in ((~severe, "#808080", 3, .29), (severe, INK, 4.5, .75)):
            a.scatter(sample.loc[mask, ref], sample.loc[mask, ENSEMBLE], s=sz,
                      color=shade, edgecolor="none", alpha=al)
        ticks = np.arange(0, high+1, 100)
        a.set(xlim=(0, high), ylim=(0, high), xticks=ticks, yticks=ticks)
        a.tick_params(labelsize=6.7, length=2)
        a.set_title(title, loc="left", fontsize=7.8, weight="bold")
    axes[0].set_ylabel("Forecast (µg m⁻³)", fontsize=7.1)
    fig.supxlabel("Verification reference (µg m⁻³)", fontsize=7.1)
    fig.savefig(FIGURES / "ground_diagnostic.pdf")
    plt.close(fig)


def main():
    d = load_evidence()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.1,
                         "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "pdf.fonttype": 42})
    summary(d)
    coverage(d)
    scatter(d)


if __name__ == "__main__":
    main()
