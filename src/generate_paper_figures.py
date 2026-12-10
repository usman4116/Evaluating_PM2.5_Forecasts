#!/usr/bin/env python3
"""
Generate 300-DPI publication figures (PNG + vector PDF) for the Punjab multi-horizon
weather & PM2.5 forecasting manuscript directly from verified project artifacts.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.dates as mdates
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "figure.titlesize": 12.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

SUBREGION_COLORS = {
    "North Punjab": "#0072B2",
    "Central Punjab": "#D55E00",
    "South Punjab": "#009E73",
}
SUBREGION_MARKERS = {
    "North Punjab": "s",
    "Central Punjab": "o",
    "South Punjab": "D",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    png_path = FIG_DIR / f"{stem}.png"
    pdf_path = FIG_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {png_path.relative_to(ROOT)} and {pdf_path.relative_to(ROOT)}")


def fig1_study_area() -> None:
    cities_df = pd.read_csv(ROOT / "data" / "processed" / "punjab_cities_reference.csv")
    with open(ROOT / "reports" / "phase2_pm25_audit.json") as f:
        p2 = json.load(f)
    with open(ROOT / "reports" / "phase3_era5_audit.json") as f:
        p3 = json.load(f)

    p2_df = pd.DataFrame(p2["per_city_summary"])
    p3_df = pd.DataFrame(p3["city_audit"])[["city", "elevation_m"]]
    df = cities_df.merge(p2_df, on="city").merge(p3_df, on="city")

    fig, (ax_map, ax_bar) = plt.subplots(
        1, 2, figsize=(13.5, 6.4), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    bbox = mpatches.Rectangle(
        (69.5, 27.5), 6.0, 7.0,
        facecolor="#F8FAFC", edgecolor="#64748B", linestyle="--", linewidth=1.0, zorder=1
    )
    ax_map.add_patch(bbox)
    ax_map.axhspan(32.70, 34.5, color="#0072B2", alpha=0.04, zorder=0)
    ax_map.axhspan(30.50, 32.70, color="#D55E00", alpha=0.04, zorder=0)
    ax_map.axhspan(27.5, 30.50, color="#009E73", alpha=0.04, zorder=0)

    cmap = plt.get_cmap("YlOrRd")
    norm = plt.Normalize(vmin=40, vmax=130)

    for sub, marker in SUBREGION_MARKERS.items():
        sub_df = df[df["subregion"] == sub]
        sizes = 45 + 32 * np.log10(sub_df["population"] / 150000.0 + 1.0)
        ax_map.scatter(
            sub_df["longitude"], sub_df["latitude"],
            c=sub_df["mean"], cmap=cmap, norm=norm,
            s=sizes * 1.4, marker=marker,
            edgecolors="#1E293B", linewidths=0.9, zorder=4
        )

    ax_map.scatter(
        [74.33589], [31.56008],
        s=265, facecolors="none", edgecolors="#DC2626", linewidths=1.8, zorder=5
    )

    # Carefully separated label offsets so zero city names touch
    offsets = {
        "Wah Cantt": (-66, 9),
        "Rawalpindi": (10, 8),
        "Jhelum": (10, 4),
        "Gujrat": (-56, -8),
        "Sialkot": (10, 6),
        "Gujranwala": (11, -2),
        "Hafizabad": (10, -13),
        "Sheikhupura": (-84, -8),
        "Lahore": (11, 7),
        "Kasur": (10, -10),
        "Chiniot": (-60, 4),
        "Sargodha": (-68, 16),
        "Faisalabad": (10, -8),
        "Jhang Sadr": (-76, -8),
        "Okara": (11, -3),
        "Sahiwal": (10, -13),
        "Multan": (-70, 12),
        "Dera Ghazi Khan": (-44, -18),
        "Bahawalpur": (10, -10),
        "Rahim Yar Khan": (10, 6),
    }

    for _, row in df.iterrows():
        dx, dy = offsets.get(row["city"], (8, 5))
        lbl = f"Lahore* ({row['mean']:.0f})" if row["city"] == "Lahore" else f"{row['city']} ({row['mean']:.0f})"
        ax_map.annotate(
            lbl,
            xy=(row["longitude"], row["latitude"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold" if row["city"] in {"Lahore", "Multan", "Faisalabad", "Rawalpindi"} else "normal",
            color="#0F172A",
            arrowprops=dict(arrowstyle="-", color="#64748B", lw=0.6, shrinkA=2, shrinkB=4),
            zorder=6,
        )

    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax_map, orientation="vertical", fraction=0.038, pad=0.025
    )
    cbar.set_label("2018–2026 Mean PM$_{2.5}$ ($\\mu$g/m$^3$)", fontsize=8.8)

    ax_map.text(69.65, 34.22, "ERA5 Domain Box (27.5°–34.5°N, 69.5°–75.5°E)", fontsize=7.8, color="#475569", style="italic")
    ax_map.text(69.68, 33.40, "North Punjab\n(Sub-montane,\n234–507 m)", fontsize=7.6, color="#0072B2", alpha=0.9)
    ax_map.text(69.68, 31.65, "Central Punjab\n(Alluvial Plain,\n159–257 m)", fontsize=7.6, color="#D55E00", alpha=0.9)
    ax_map.text(69.68, 29.05, "South Punjab\n(Indus/Cholistan,\n85–128 m)", fontsize=7.6, color="#009E73", alpha=0.9)

    # Scale bar cleanly placed in open lower-left below Rahim Yar Khan
    ax_map.plot([69.75, 70.80], [27.80, 27.80], color="#0F172A", lw=2.4, zorder=6)
    ax_map.text(70.275, 27.94, "100 km", ha="center", fontsize=7.8, color="#0F172A", fontweight="bold")

    legend_handles = [
        Line2D([0], [0], marker=m, color="w", label=s, markerfacecolor="#CBD5E1",
               markeredgecolor="#1E293B", markersize=7.5)
        for s, m in SUBREGION_MARKERS.items()
    ] + [
        Line2D([0], [0], marker="o", color="w", label="OpenAQ Ref. Station #8664 (*)",
               markerfacecolor="none", markeredgecolor="#DC2626", markeredgewidth=1.6, markersize=8.5)
    ]
    ax_map.legend(handles=legend_handles, loc="lower right", frameon=True, framealpha=0.94, fontsize=7.7)

    ax_map.set_xlim(69.3, 75.7)
    ax_map.set_ylim(27.3, 34.7)
    ax_map.set_xlabel("Longitude (°E)")
    ax_map.set_ylabel("Latitude (°N)")
    ax_map.grid(True, linestyle=":", alpha=0.35)
    ax_map.set_title("(a) 20 Punjab Study Cities & Spatial PM$_{2.5}$ Baseline", loc="left", pad=8)

    df_s = df.sort_values("mean", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_s))

    for i, r in df_s.iterrows():
        col = SUBREGION_COLORS[r["subregion"]]
        ax_bar.hlines(i, r["min"], r["max"], color=col, alpha=0.35, lw=2.2, zorder=2)
        low_sd = max(r["min"], r["mean"] - r["std"])
        high_sd = min(r["max"], r["mean"] + r["std"])
        ax_bar.hlines(i, low_sd, high_sd, color=col, alpha=0.85, lw=5.0, zorder=3)
        ax_bar.scatter(r["mean"], i, color="#0F172A", s=26, zorder=4)
        ax_bar.scatter(r["median"], i, color="white", edgecolors="#0F172A", s=16, linewidths=0.8, zorder=5)

    ax_bar.axvline(15, color="#0284C7", linestyle="--", lw=1.2, zorder=1)
    ax_bar.axvline(35, color="#B91C1C", linestyle="-.", lw=1.2, zorder=1)
    # Place threshold annotations in clean open space at the very top of Panel (b)
    ax_bar.text(11.5, 20.1, "WHO\n(15)", color="#0284C7", fontsize=7.4, ha="right", va="top", fontweight="bold")
    ax_bar.text(38.0, 20.1, "PEQS 24h\n(35)", color="#B91C1C", fontsize=7.4, ha="left", va="top", fontweight="bold")

    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([f"{r['city']} ({r['elevation_m']:.0f} m)" for _, r in df_s.iterrows()], fontsize=8.0)
    ax_bar.set_xlabel("Daily PM$_{2.5}$ Concentration ($\\mu$g/m$^3$, 2018–2026)")
    ax_bar.set_xlim(0, 395)
    ax_bar.set_ylim(-0.7, 20.6)
    ax_bar.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax_bar.set_title("(b) City-Level PM$_{2.5}$ Mean, Median, ±1 SD & Extremes", loc="left", pad=8)

    bar_handles = [
        mpatches.Patch(color=c, alpha=0.85, label=s) for s, c in SUBREGION_COLORS.items()
    ] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#0F172A", markersize=5.5, label="Mean"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#0F172A", markersize=5, label="Median"),
    ]
    ax_bar.legend(handles=bar_handles, loc="lower right", frameon=True, framealpha=0.94, fontsize=7.6)

    plt.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_punjab_study_area")


def fig2_horizon_progression() -> None:
    v1 = pd.read_csv(ROOT / "reports" / "pm25_benchmark_metrics.csv")
    v2 = pd.read_csv(ROOT / "reports" / "v2_pm25_benchmark_metrics.csv")

    v1t = v1[v1["split"] == "test"]
    v2t = v2[v2["split"] == "test"]

    horizons = [1, 3, 7]

    def get_series(df_src, model_name, regime=None, col="rmse"):
        vals = []
        for h in horizons:
            q = df_src[(df_src["horizon_days"] == h) & (df_src["model"] == model_name)]
            if regime is not None:
                q = q[q["regime"] == regime]
            vals.append(float(q[col].iloc[0]))
        return vals

    tiers = [
        ("Persistence Baseline", get_series(v1t, "Persistence"), get_series(v1t, "Persistence", col="r2"), "#64748B", "--", "o"),
        ("V1 Ensemble (Stage-1 5-Var ML)", get_series(v1t, "Ensemble"), get_series(v1t, "Ensemble", col="r2"), "#E69F00", "-.", "^"),
        ("V2 Stage-1 10-Var Ensemble", get_series(v2t, "Ensemble", "v2_Stage1_10Var"), get_series(v2t, "Ensemble", "v2_Stage1_10Var", "r2"), "#0072B2", ":", "s"),
        ("V2 Archived-GFS Weighted Ensemble", get_series(v2t, "Ensemble", "v2_Archived_GFS_Weighted"), get_series(v2t, "Ensemble", "v2_Archived_GFS_Weighted", "r2"), "#D55E00", "-", "D"),
        ("ERA5 Reanalysis Oracle Upper Bound", get_series(v1t, "XGBoost_ERA5_Oracle_Ablation"), get_series(v1t, "XGBoost_ERA5_Oracle_Ablation", col="r2"), "#009E73", "--", "*"),
    ]

    fig = plt.figure(figsize=(13.6, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.15], height_ratios=[1, 1], hspace=0.34, wspace=0.28)
    ax_rmse = fig.add_subplot(gs[0, 0])
    ax_r2 = fig.add_subplot(gs[1, 0])
    ax_fam = fig.add_subplot(gs[:, 1])

    for label, rmses, r2s, col, ls, mk in tiers:
        lw = 2.5 if "Weighted" in label else 1.7
        ms = 7.5 if mk == "*" else 5.5
        ax_rmse.plot(horizons, rmses, color=col, linestyle=ls, marker=mk, lw=lw, markersize=ms, label=label)
        ax_r2.plot(horizons, r2s, color=col, linestyle=ls, marker=mk, lw=lw, markersize=ms, label=label)

    v2_rmses = tiers[3][1]
    orac_rmses = tiers[4][1]
    pers_rmses = tiers[0][1]
    for h, pr, v2r, orr in zip(horizons, pers_rmses, v2_rmses, orac_rmses):
        ax_rmse.annotate(f"{v2r:.2f}", (h, v2r), textcoords="offset points", xytext=(10, -2), ha="left", fontsize=7.8, fontweight="bold", color="#D55E00")
        ax_rmse.annotate(f"{orr:.2f}", (h, orr), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.6, color="#009E73")
        ax_rmse.annotate(f"{pr:.2f}", (h, pr), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.6, color="#475569")

    v2_r2s = tiers[3][2]
    orac_r2s = tiers[4][2]
    pers_r2s = tiers[0][2]
    for h, pr2, v2r2, orr2 in zip(horizons, pers_r2s, v2_r2s, orac_r2s):
        ax_r2.annotate(f"{v2r2:.3f}", (h, v2r2), textcoords="offset points", xytext=(9, -1), ha="left", fontsize=7.8, fontweight="bold", color="#D55E00")
        ax_r2.annotate(f"{orr2:.3f}", (h, orr2), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.6, color="#009E73")
        ax_r2.annotate(f"{pr2:.3f}", (h, pr2), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color="#475569")

    ax_rmse.set_xticks(horizons)
    ax_rmse.set_xticklabels(["+1 Day", "+3 Days", "+7 Days"])
    ax_rmse.set_xlim(0.5, 7.9)
    ax_rmse.set_ylabel("Test RMSE ($\\mu$g/m$^3$)")
    ax_rmse.set_ylim(15.2, 36.8)
    ax_rmse.grid(True, linestyle=":", alpha=0.35)
    ax_rmse.set_title("(a) Operational Gap Closure Across Horizons (2026 Test, N=4,420)", loc="left", fontsize=9.8)
    ax_rmse.legend(loc="upper center", ncol=2, fontsize=6.8, frameon=True, framealpha=0.94)

    ax_r2.axhline(0, color="#94A3B8", lw=0.9, linestyle="-")
    ax_r2.set_xticks(horizons)
    ax_r2.set_xticklabels(["+1 Day (24 h)", "+3 Days (72 h)", "+7 Days (168 h)"])
    ax_r2.set_xlim(0.5, 7.9)
    ax_r2.set_ylabel("Test Coefficient of Determination ($R^2$)")
    ax_r2.set_ylim(-0.20, 0.72)
    ax_r2.grid(True, linestyle=":", alpha=0.35)
    ax_r2.set_title("(b) Explained Variance ($R^2$) vs. Persistence & ERA5 Oracle", loc="left", fontsize=9.8)

    fam_rows = [
        ("Persistence\n(Baseline)", "V1_Pers"),
        ("LSTM\n(V1 Stage-1)", "V1_LSTM"),
        ("GRU\n(V1 Stage-1)", "V1_GRU"),
        ("V1 Ensemble\n(Stage-1)", "V1_Ens"),
        ("RandomForest\n(V2 GFS-W)", "RandomForest"),
        ("LGBM L2\n(V2 GFS-W)", "LGBM_L2"),
        ("XGB L2\n(V2 GFS-W)", "XGB_L2"),
        ("LGBM Huber\n(V2 GFS-W)", "LGBM_Huber"),
        ("LGBM Log1p\n(V2 GFS-W)", "LGBM_Log1p"),
        ("Ridge Log1p\n(V2 GFS-W)", "Ridge_Log1p"),
        ("XGB Log1p\n(V2 GFS-W)", "XGB_Log1p"),
        ("V2 Ensemble\n(Weighted)", "Ensemble"),
    ]

    h_colors = {1: "#0072B2", 3: "#E69F00", 7: "#CC79A7"}
    y_base = np.arange(len(fam_rows))
    bar_h = 0.25

    for idx_h, h in enumerate([1, 3, 7]):
        vals = []
        for _, key in fam_rows:
            if key == "V1_Pers":
                vals.append(float(v1t[(v1t["horizon_days"] == h) & (v1t["model"] == "Persistence")]["rmse"].iloc[0]))
            elif key == "V1_LSTM":
                vals.append(float(v1t[(v1t["horizon_days"] == h) & (v1t["model"] == "LSTM")]["rmse"].iloc[0]))
            elif key == "V1_GRU":
                vals.append(float(v1t[(v1t["horizon_days"] == h) & (v1t["model"] == "GRU")]["rmse"].iloc[0]))
            elif key == "V1_Ens":
                vals.append(float(v1t[(v1t["horizon_days"] == h) & (v1t["model"] == "Ensemble")]["rmse"].iloc[0]))
            else:
                vals.append(float(v2t[(v2t["horizon_days"] == h) & (v2t["regime"] == "v2_Archived_GFS_Weighted") & (v2t["model"] == key)]["rmse"].iloc[0]))
        offset = (1 - idx_h) * bar_h
        bars = ax_fam.barh(y_base + offset, vals, height=bar_h, color=h_colors[h], alpha=0.9, label=f"+{h} Day RMSE")
        if h == 1:
            for bar, v in zip(bars, vals):
                ax_fam.text(v + 0.18, bar.get_y() + bar.get_height() / 2, f"{v:.2f}", va="center", fontsize=7.1, color="#1E293B")

    ax_fam.set_yticks(y_base)
    ax_fam.set_yticklabels([lbl for lbl, _ in fam_rows], fontsize=8.0)
    ax_fam.set_xlabel("Held-Out 2026 Test RMSE ($\\mu$g/m$^3$)")
    ax_fam.set_xlim(14.5, 31.2)
    ax_fam.axhline(3.5, color="#94A3B8", linestyle="--", lw=0.9)
    ax_fam.text(30.9, 3.25, "V1 Autoregressive / RNN", ha="right", va="top", fontsize=7.3, color="#64748B", style="italic")
    ax_fam.text(30.9, 3.72, "V2 Archived GFS Weighted (Duan Log1p + Trees)", ha="right", va="bottom", fontsize=7.3, color="#D55E00", style="italic",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax_fam.grid(True, axis="x", linestyle=":", alpha=0.35)
    # Place legend in open upper-right corner away from all persistence bars
    ax_fam.legend(loc="upper right", frameon=True, framealpha=0.94, fontsize=8.0)
    ax_fam.set_title("(c) Individual Model Family & Loss Comparison (+1d Labelled)", loc="left", fontsize=9.8)

    save_fig(fig, "fig2_horizon_progression")


def fig3_weather_calibration() -> None:
    cal_df = pd.read_csv(ROOT / "reports" / "weather_stage1_vs_gfs_calibrated.csv")

    vars_order = [
        ("pressure_msl_mean_hpa", "MSLP\n(hPa)"),
        ("temp_mean_c", "Temp Mean\n(°C)"),
        ("shortwave_radiation_mean_wm2", "Solar Rad.\n(W/m²)"),
        ("dewpoint_depression_c", "Dewpt Dep.\n(°C)"),
        ("v10_mean_ms", "V10 Wind\n(m/s)"),
        ("rh_mean_pct", "Rel. Humid.\n(%)"),
        ("u10_mean_ms", "U10 Wind\n(m/s)"),
        ("wind_speed_mean_ms", "Wind Spd.\n(m/s)"),
        ("temp_diurnal_range_c", "Diurn. Rng.\n(°C)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 7.2), gridspec_kw={"height_ratios": [1.05, 0.98]})

    for ax, h, title_tag in zip([axes[0, 0], axes[0, 1], axes[1, 0]], [1, 3, 7], ["(a) Horizon +1 Day", "(b) Horizon +3 Days", "(c) Horizon +7 Days"]):
        sub = cal_df[cal_df["horizon_days"] == h].set_index("variable")
        vkeys = [k for k, _ in vars_order]
        vlabels = [lbl for _, lbl in vars_order]
        x = np.arange(len(vkeys))
        w = 0.27

        s1 = [float(sub.loc[k, "stage1_r2"]) for k in vkeys]
        g_raw = [max(-0.35, float(sub.loc[k, "gfs_raw_r2"])) for k in vkeys]
        g_raw_true = [float(sub.loc[k, "gfs_raw_r2"]) for k in vkeys]
        g_cal = [float(sub.loc[k, "gfs_cal_r2"]) for k in vkeys]

        ax.bar(x - w, s1, width=w, color="#0072B2", label="Stage-1 ML (ERA5 Lags)")
        ax.bar(x, g_raw, width=w, color="#94A3B8", label="Raw NOAA GFS")
        ax.bar(x + w, g_cal, width=w, color="#D55E00", label="Calibrated GFS (Train Affine)")

        for xi, raw_val in zip(x, g_raw_true):
            if raw_val < -0.35:
                ax.text(xi, -0.32, f"{raw_val:.1f}", ha="center", va="bottom", fontsize=6.6, color="#FFFFFF", fontweight="bold", rotation=90)

        ax.axhline(0, color="#1E293B", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(vlabels, fontsize=7.4, rotation=18, ha="right")
        ax.set_ylabel("Test $R^2$ vs. ERA5")
        ax.set_ylim(-0.42, 1.18)
        ax.grid(True, axis="y", linestyle=":", alpha=0.35)
        ax.set_title(f"{title_tag}: Driver $R^2$ (2026 Test, N=4,700)", loc="left", fontsize=9.8)
        if h == 1:
            ax.legend(loc="upper right", fontsize=7.5, frameon=True, framealpha=0.94)

    ax_mae = axes[1, 1]
    ax_twin = ax_mae.twinx()
    ax_twin.spines["top"].set_visible(False)

    rh_sub = cal_df[cal_df["variable"] == "rh_mean_pct"].set_index("horizon_days")
    mslp_sub = cal_df[cal_df["variable"] == "pressure_msl_mean_hpa"].set_index("horizon_days")
    h_list = [1, 3, 7]
    x_h = np.arange(len(h_list))
    w_h = 0.22

    ax_mae.bar(x_h - w_h, [rh_sub.loc[h, "gfs_raw_mae"] for h in h_list], width=w_h, color="#94A3B8", alpha=0.82, label="RH: GFS Raw MAE")
    ax_mae.bar(x_h, [rh_sub.loc[h, "gfs_cal_mae"] for h in h_list], width=w_h, color="#D55E00", alpha=0.92, label="RH: GFS Calibrated MAE")
    ax_mae.bar(x_h + w_h, [rh_sub.loc[h, "stage1_mae"] for h in h_list], width=w_h, color="#0072B2", alpha=0.92, label="RH: Stage-1 ML MAE")

    for i, h in enumerate(h_list):
        ax_mae.text(x_h[i] - w_h, rh_sub.loc[h, "gfs_raw_mae"] + 0.7, f"{rh_sub.loc[h, 'gfs_raw_mae']:.1f}%", ha="center", va="bottom", fontsize=7.2, color="#475569", fontweight="bold")
        ax_mae.text(x_h[i], rh_sub.loc[h, "gfs_cal_mae"] * 0.5, f"{rh_sub.loc[h, 'gfs_cal_mae']:.1f}%", ha="center", va="center", fontsize=7.3, color="white", fontweight="bold")
        ax_mae.text(x_h[i] + w_h, rh_sub.loc[h, "stage1_mae"] + 0.6, f"{rh_sub.loc[h, 'stage1_mae']:.1f}%", ha="center", fontsize=7.3, color="#0072B2")

    ax_twin.plot(x_h, [mslp_sub.loc[h, "gfs_cal_mae"] for h in h_list], "k-o", lw=2.0, markersize=6, label="MSLP: GFS Cal. MAE (R-axis)")
    ax_twin.plot(x_h, [mslp_sub.loc[h, "stage1_mae"] for h in h_list], "g--^", lw=1.8, markersize=6, label="MSLP: Stage-1 MAE (R-axis)")

    ax_mae.set_xticks(x_h)
    ax_mae.set_xticklabels(["+1 Day", "+3 Days", "+7 Days"])
    ax_mae.set_ylabel("Relative Humidity MAE (%)", color="#1E293B")
    ax_twin.set_ylabel("Mean Sea-Level Pressure MAE (hPa)", color="#0F172A")
    # Extra vertical headspace so top 2-column legend never collides with 28.5% bars
    ax_mae.set_ylim(0, 44.0)
    ax_twin.set_ylim(0, 4.4)
    ax_mae.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_mae.set_title("(d) Dry-Bias Removal (RH) & Synoptic Advantage (MSLP)", loc="left", fontsize=9.8)

    h1, l1 = ax_mae.get_legend_handles_labels()
    h2, l2 = ax_twin.get_legend_handles_labels()
    ax_mae.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.9, frameon=True, framealpha=0.95, ncol=2)

    plt.tight_layout(h_pad=2.0, w_pad=1.8)
    save_fig(fig, "fig3_weather_gfs_calibration")


def fig4_openaq_validation() -> None:
    oa = pd.read_csv(ROOT / "data" / "processed" / "lahore_wb_vs_openaq.csv")
    oa["date_dt"] = pd.to_datetime(oa["date"])
    oa = oa.sort_values("date_dt").reset_index(drop=True)

    n_overlap = len(oa)
    oa_mean = float(oa["openaq_pm25_mean"].mean())
    wb_mean = float(oa["wb_modeled_pm25"].mean())
    bias_mean = float(oa["diff_wb_minus_openaq"].mean())
    r_val = float(oa["openaq_pm25_mean"].corr(oa["wb_modeled_pm25"]))
    mae_val = float(oa["abs_diff"].mean())

    full_idx = pd.date_range(oa["date_dt"].min(), oa["date_dt"].max(), freq="D")
    ts = oa.set_index("date_dt").reindex(full_idx)
    ts["oa_roll30"] = ts["openaq_pm25_mean"].rolling(30, min_periods=10).mean()
    ts["wb_roll30"] = ts["wb_modeled_pm25"].rolling(30, min_periods=10).mean()

    fig, (ax_ts, ax_sc) = plt.subplots(
        1, 2, figsize=(13.5, 5.3), gridspec_kw={"width_ratios": [1.35, 1.0]}
    )

    ax_ts.scatter(oa["date_dt"], oa["openaq_pm25_mean"], s=5, color="#D55E00", alpha=0.22, label="OpenAQ Daily (ID=8664)")
    ax_ts.scatter(oa["date_dt"], oa["wb_modeled_pm25"], s=5, color="#0072B2", alpha=0.22, label="World Bank Daily (Lahore)")
    ax_ts.plot(ts.index, ts["oa_roll30"], color="#B91C1C", lw=1.9, label="OpenAQ 30-day Rolling Mean")
    ax_ts.plot(ts.index, ts["wb_roll30"], color="#0369A1", lw=1.9, label="World Bank 30-day Rolling Mean")

    for yr in range(2019, 2025):
        ax_ts.axvspan(pd.Timestamp(f"{yr}-11-01"), pd.Timestamp(f"{yr+1}-01-31"), color="#F59E0B", alpha=0.07, zorder=0)
    ax_ts.axvspan(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-02-18"), color="#DC2626", alpha=0.08, zorder=0)

    ax_ts.annotate(
        "Jan–Feb 2025 Decoupling\n(OpenAQ 207.6 vs. WB 99.3 $\\mu$g/m$^3$, r = -0.17)",
        xy=(pd.Timestamp("2025-01-25"), 215),
        xytext=(pd.Timestamp("2022-04-01"), 445),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#DC2626", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#DC2626", lw=1.1),
    )

    ax_ts.set_ylim(0, 540)
    ax_ts.xaxis.set_major_locator(mdates.YearLocator())
    ax_ts.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_ts.set_xlabel(f"Date (2019–2025 Overlap Window, N={n_overlap:,} Complete Days)")
    ax_ts.set_ylabel("Daily PM$_{2.5}$ ($\\mu$g/m$^3$)")
    ax_ts.grid(True, linestyle=":", alpha=0.35)
    ax_ts.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.94)
    ax_ts.set_title("(a) Lahore Reference Monitor (US Consulate) vs. World Bank Time Series", loc="left", fontsize=9.8)

    def seas_lbl(m):
        if m in [11, 12, 1, 2]:
            return "Winter/Smog (Nov–Feb)"
        elif m in [3, 4, 5, 6]:
            return "Pre-Monsoon (Mar–Jun)"
        else:
            return "Monsoon/Post (Jul–Oct)"

    oa["season"] = oa["date_dt"].dt.month.apply(seas_lbl)
    s_cols = {
        "Winter/Smog (Nov–Feb)": "#B91C1C",
        "Pre-Monsoon (Mar–Jun)": "#E69F00",
        "Monsoon/Post (Jul–Oct)": "#009E73",
    }

    for s_name, col in s_cols.items():
        sub = oa[oa["season"] == s_name]
        ax_sc.scatter(sub["openaq_pm25_mean"], sub["wb_modeled_pm25"], s=14, alpha=0.48, color=col, edgecolors="none", label=s_name)

    ax_sc.plot([12, 600], [12, 600], "k--", lw=1.2, label="1:1 Parity Line")
    x_v = oa["openaq_pm25_mean"].values
    y_v = oa["wb_modeled_pm25"].values
    slope, intercept = np.polyfit(x_v, y_v, 1)
    xs = np.linspace(15, 480, 120)
    ax_sc.plot(xs, slope * xs + intercept, color="#0F172A", lw=1.6, label=f"OLS Fit (y={slope:.2f}x+{intercept:.1f})")

    stats_txt = (
        f"N = {n_overlap:,} complete days\n"
        f"OpenAQ Mean: {oa_mean:.2f} $\\mu$g/m$^3$\n"
        f"World Bank Mean: {wb_mean:.2f} $\\mu$g/m$^3$\n"
        f"Mean Bias (WB - OA): {bias_mean:.2f} $\\mu$g/m$^3$\n"
        f"Pearson r = {r_val:.3f}, MAE = {mae_val:.2f}"
    )
    ax_sc.text(
        0.04, 0.96, stats_txt, transform=ax_sc.transAxes, va="top", fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#64748B", alpha=0.94)
    )

    ax_sc.set_xscale("log")
    ax_sc.set_yscale("log")
    ax_sc.set_xlim(12, 650)
    ax_sc.set_ylim(12, 650)
    ax_sc.set_xlabel("OpenAQ Ground Observation PM$_{2.5}$ ($\\mu$g/m$^3$, log scale)")
    ax_sc.set_ylabel("World Bank Modeled PM$_{2.5}$ ($\\mu$g/m$^3$, log scale)")
    ax_sc.grid(True, which="both", linestyle=":", alpha=0.3)
    ax_sc.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.94)
    ax_sc.set_title("(b) Gridded Attenuation & Saturation Above ~150 $\\mu$g/m$^3$", loc="left", fontsize=9.8)

    plt.tight_layout(w_pad=2.0)
    save_fig(fig, "fig4_openaq_lahore_validation")


def fig5_city_skill_and_drivers() -> None:
    c_df = pd.read_csv(ROOT / "reports" / "v2_city_test_metrics.csv")
    s_df = pd.read_csv(ROOT / "reports" / "v2_seasonal_test_metrics.csv")
    corr_df = pd.read_csv(ROOT / "reports" / "punjab_feature_correlations.csv").rename(columns={"Unnamed: 0": "feature"})

    refs = pd.read_csv(ROOT / "data" / "processed" / "punjab_cities_reference.csv")[["city", "latitude"]]
    piv = c_df.pivot(index=["city", "subregion"], columns="horizon_days", values="rmse_skill_vs_persistence_pct").reset_index()
    piv = piv.merge(refs, on="city").sort_values("latitude", ascending=True).reset_index(drop=True)

    fig = plt.figure(figsize=(13.6, 6.5))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0], hspace=0.38, wspace=0.28)
    ax_city = fig.add_subplot(gs[:, 0])
    ax_seas = fig.add_subplot(gs[0, 1])
    ax_corr = fig.add_subplot(gs[1, 1])

    y = np.arange(len(piv))
    bh = 0.25
    ax_city.barh(y - bh, piv[1], height=bh, color="#0072B2", alpha=0.9, label="+1d Skill vs. Persistence (%)")
    ax_city.barh(y, piv[3], height=bh, color="#D55E00", alpha=0.9, label="+3d Skill vs. Persistence (%)")
    ax_city.barh(y + bh, piv[7], height=bh, color="#009E73", alpha=0.9, label="+7d Skill vs. Persistence (%)")

    for i, r in piv.iterrows():
        ax_city.text(r[3] + 0.35, i, f"{r[3]:.1f}%", va="center", fontsize=7.2, fontweight="bold", color="#B45309")

    ax_city.set_yticks(y)
    ax_city.set_yticklabels([f"{r['city']} ({r['subregion'].split()[0]})" for _, r in piv.iterrows()], fontsize=8.0)
    ax_city.set_xlabel("RMSE Reduction Over Persistence Baseline (%, 2026 Test)")
    ax_city.set_xlim(0, 46.5)
    ax_city.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax_city.legend(loc="lower right", fontsize=7.8, frameon=True, framealpha=0.94)
    ax_city.set_title("(a) 20-City Multi-Horizon RMSE Skill Ranked South → North (+3d Labelled)", loc="left", fontsize=9.8)

    seasons_order = ["Winter (Jan-Feb)", "Pre-Monsoon/Summer (Mar-Jun)", "Monsoon (Jul-Aug)"]
    s_labels = ["Winter\n(Jan–Feb)", "Pre-Monsoon\n(Mar–Jun)", "Monsoon\n(Jul–Aug)"]
    xs = np.arange(len(seasons_order))
    bw = 0.13
    colors_p = {1: "#94A3B8", 3: "#64748B", 7: "#475569"}
    colors_v = {1: "#56B4E9", 3: "#D55E00", 7: "#009E73"}

    for idx_h, h in enumerate([1, 3, 7]):
        sub = s_df[s_df["horizon_days"] == h].set_index("season")
        p_vals = [float(sub.loc[s, "pers_rmse"]) for s in seasons_order]
        v_vals = [float(sub.loc[s, "v2_rmse"]) for s in seasons_order]
        off = (idx_h - 1) * (2.1 * bw)
        ax_seas.bar(xs + off - bw / 2, p_vals, width=bw, color=colors_p[h], alpha=0.55, edgecolor="#475569", hatch="//", label=f"+{h}d Pers")
        bars_v = ax_seas.bar(xs + off + bw / 2, v_vals, width=bw, color=colors_v[h], alpha=0.92, label=f"+{h}d V2 Ens")
        for b, sv, pv in zip(bars_v, v_vals, p_vals):
            pct = 100 * (1 - sv / pv)
            ax_seas.text(b.get_x() + b.get_width() / 2, sv + 0.6, f"-{pct:.0f}%", ha="center", va="bottom", fontsize=6.7, fontweight="bold", color="#1E293B")

    ax_seas.set_xticks(xs)
    ax_seas.set_xticklabels(s_labels, fontsize=8.2)
    ax_seas.set_ylabel("2026 Test RMSE ($\\mu$g/m$^3$)")
    ax_seas.set_ylim(0, 46.5)
    ax_seas.grid(True, axis="y", linestyle=":", alpha=0.35)
    ax_seas.legend(loc="upper right", ncol=3, fontsize=6.7, frameon=True, framealpha=0.94)
    ax_seas.set_title("(b) Seasonal RMSE: Persistence (Hatched) vs. V2 Ensemble", loc="left", fontsize=9.8)

    pretty_names = {
        "temp_diurnal_range_c": "Diurnal Temp. Range",
        "latitude": "Latitude (°N)",
        "longitude": "Longitude (°E)",
        "rain_sum_mm": "Daily Rainfall",
        "pressure_msl_mean_hpa": "Mean Sea-Level Press.",
        "wind_speed_mean_ms": "10m Wind Speed",
        "rh_mean_pct": "Relative Humidity",
        "dewpoint_depression_c": "Dewpoint Depression",
        "temp_mean_c": "2m Mean Temp.",
        "shortwave_radiation_mean_wm2": "Shortwave Radiation",
    }
    corr_df["label"] = corr_df["feature"].map(pretty_names)
    corr_df = corr_df.iloc[corr_df["spearman_rho"].abs().argsort()].reset_index(drop=True)
    yc = np.arange(len(corr_df))
    ch = 0.34
    ax_corr.barh(yc - ch / 2, corr_df["pearson_r"], height=ch, color="#0072B2", alpha=0.88, label="Pearson r")
    ax_corr.barh(yc + ch / 2, corr_df["spearman_rho"], height=ch, color="#D55E00", alpha=0.88, label="Spearman $\\rho$")
    ax_corr.axvline(0, color="#1E293B", lw=0.8)
    ax_corr.set_yticks(yc)
    ax_corr.set_yticklabels(corr_df["label"], fontsize=7.9)
    ax_corr.set_xlabel("Correlation with Daily PM$_{2.5}$ (2018–2026)")
    ax_corr.set_xlim(-0.50, 0.52)
    ax_corr.grid(True, axis="x", linestyle=":", alpha=0.35)
    ax_corr.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.94)
    ax_corr.set_title("(c) Physical Meteorological & Geographic Drivers of PM$_{2.5}$", loc="left", fontsize=9.8)

    save_fig(fig, "fig5_city_skill_seasonal_drivers")


def main() -> None:
    fig1_study_area()
    fig2_horizon_progression()
    fig3_weather_calibration()
    fig4_openaq_validation()
    fig5_city_skill_and_drivers()
    print("All 5 publication figures generated successfully.")


if __name__ == "__main__":
    main()
