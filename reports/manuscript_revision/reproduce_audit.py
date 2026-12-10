"""Re-score the saved Punjab forecasts, add train-only baselines, and generate audit figures.

From the project root: .venv/bin/python reports/manuscript_revision/reproduce_audit.py
Use --replay-bundles only with the trusted, locally trained model files (pickle).
Use --world-bank-zip PATH to cross-check the local PM2.5 extract against the source archive.
"""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from textwrap import fill
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "data" / "processed"
sys.path.insert(0, str(ROOT / "src"))

KEY = ["location_id", "split", "horizon_days", "date", "target_date"]
HORIZONS = (1, 3, 7)
CAT_CUTS = np.array([91, 355, 555, 1255, 2255])  # EPA breakpoints in tenths


def summary(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    return dict(
        n=len(y), mae=float(np.abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
        r2=float(1 - (e**2).sum() / ((y - y.mean())**2).sum()),
        bias=float(e.mean()), pearson_r=float(np.corrcoef(y, p)[0, 1]),
    )


def paired_blocks(g, comparator, h):
    # Use consecutive calendar days as blocks, with missing evaluation dates retained as zeros
    # in the sums/counts; keep all cities together on each day.
    days = pd.date_range(g.date.min(), g.date.max())
    ds = g.assign(a=(g.pred_V2_Ensemble - g.actual_pm25)**2,
                  b=(g[comparator] - g.actual_pm25)**2, n=1)
    sums = ds.groupby(pd.to_datetime(ds.date))[["a", "b", "n"]].sum().reindex(days, fill_value=0).to_numpy()
    bands = {}
    for size in [7, 14, 21]:
        rng = np.random.default_rng(2026 + h + size)
        starts = rng.integers(0, len(days) - size + 1, size=(4000, int(np.ceil(len(days) / size))))
        indices = (starts[:, :, None] + np.arange(size)).reshape(4000, -1)[:, :len(days)]
        totals = sums[indices].sum(axis=1)
        delta = np.sqrt(totals[:, 0] / totals[:, 2]) - np.sqrt(totals[:, 1] / totals[:, 2])
        bands[size] = np.quantile(delta, [.025, .975]).round(4).tolist()
    return bands


def categories(y):
    return np.searchsorted(CAT_CUTS, np.floor(np.asarray(y) * 10), side="right")


def event(y, p, threshold):
    positive = categories(y) >= threshold
    forecast = categories(p) >= threshold
    tp = int((positive & forecast).sum())
    ap = int(positive.sum())
    pp = int(forecast.sum())
    return dict(actual=ap, flagged=pp, tp=tp, fp=pp-tp, fn=ap-tp,
                recall=tp/ap if ap else None, precision=tp/pp if pp else None)


def weather_results(panel):
    from upgrade_accuracy_pipeline import ALL_10_WEATHER
    res = {}
    for h in HORIZONS:
        available = panel[f"gfs_d{h}_temp_mean_c"].notna()
        train = panel.loc[available & panel.split.eq("train")]
        test = panel.loc[available & panel.split.eq("test")]
        weather = {}
        for name in ALL_10_WEATHER:
            y = test[f"target_{name}_h{h}"]
            weather[name] = {}
            for label, col in [("stage1", f"pred_{name}_h{h}"), ("raw", f"gfs_d{h}_{name}"), ("cal", f"gfs_cal_{name}_h{h}")]:
                weather[name][label] = summary(y, test[col])
        res[h] = dict(calibration_n=len(train), test_n=len(test), weather=weather)
    raw_checks = []
    for p in sorted((ROOT / "data" / "raw" / "gfs_archived_runs").glob("*.json.gz")):
        with gzip.open(p, "rt") as f:
            payload = json.load(f)
        hours = pd.DataFrame(payload["hourly"])
        raw_checks.append((len(hours), bool(hours.time.is_unique), int(hours.isna().sum().sum()),
                           sorted(hours.time.str[:10].value_counts().unique().tolist()),
                           all(u == "m/s" for k, u in payload["hourly_units"].items() if k.startswith("wind_speed"))))
    assert len(raw_checks) == 20
    assert all(count == 942*24 and unique and missing == 0 and day_hours == [24] and mps
               for count, unique, missing, day_hours, mps in raw_checks)
    return res


def check_archive(file, pm):
    count = 0
    chunks = []
    with zipfile.ZipFile(file) as zf, zf.open(zf.namelist()[0]) as f:
        for c in pd.read_csv(f, chunksize=250_000, usecols=["adm0_wb_a3", "adm1cd_c", "geonameid", "date", "pm25"]):
            count += len(c)
            chunks.append(c[c.adm0_wb_a3.eq("PAK") & c.adm1cd_c.eq("PAK006") & c.geonameid.isin(pm.geonameid)])
    raw = pd.concat(chunks)
    raw["date"] = pd.to_datetime(raw.date).dt.strftime("%Y-%m-%d")
    check = raw.merge(pm, on=["geonameid", "date"], how="outer", validate="1:1", indicator=True)
    assert check._merge.eq("both").all()
    np.testing.assert_allclose(check.pm25_x, check.pm25_y, rtol=0, atol=1e-10)
    return dict(archive_rows=count, matched_rows=len(check), max_abs_difference=float(abs(check.pm25_x - check.pm25_y).max()))


def verify_station(aq):
    files = sorted((ROOT / "data" / "raw" / "openaq").rglob("*.csv.gz"))
    raw = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    raw["value"] = pd.to_numeric(raw["value"], errors="coerce")
    pm = raw.loc[raw.parameter.eq("pm25") & raw.value.between(0, 2000)].copy()
    pm["t"] = pd.to_datetime(pm.datetime, utc=True).dt.tz_convert("Asia/Karachi")
    assert pm.t.notna().all() and pm.t.dt.floor("h").is_unique
    assert pm.units.eq("µg/m³").all() and pm.sensors_id.nunique() == 1
    daily = pm.groupby(pm.t.dt.strftime("%Y-%m-%d").rename("date")).value.agg(["size", "mean"])
    joined = daily.loc[daily["size"].ge(18)].reset_index().merge(aq, on="date", how="outer", validate="1:1")
    np.testing.assert_allclose(joined["mean"], joined.openaq_pm25_mean, atol=1e-10, rtol=0)
    return dict(cached_files=len(files), raw_rows=len(raw), valid_unique_hourly_rows=len(pm),
                eligible_days=len(joined))


def draw_figures(results, ground, cities):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "savefig.dpi": 160})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.05, 3.65), layout="constrained")
    hs = list(HORIZONS)
    for label, key, color, style in [
        ("Persistence", "pred_Persistence", "#596777", ":"),
        ("PM history + calendar", "pm_only", "#cd702a", "--"),
        ("V2 archived GFS", "pred_V2_Ensemble", "#006c72", "-"),
        ("V2 with flat PM history", "flat_history", "#975e87", "-."),
    ]:
        if key not in results[1]["point"]:
            continue
        ax.plot(hs, [results[h]["point"][key]["rmse"] for h in hs], marker="o", label=label, lw=2.3, c=color, ls=style)
    ax.set(title="A   Error against World Bank estimates", ylabel="RMSE (µg/m³)", xlabel="Lead (calendar days)", xticks=hs)
    ax.set_ylim(16, 30)
    ax.legend(frameon=False, fontsize=8.1, loc="lower right", borderpad=.1, labelspacing=.28)
    ax.grid(axis="y", alpha=.24)
    xx, yy = ground.openaq_pm25_mean, ground.pm25
    cap = max(xx.max(), yy.max()) * 1.04
    bx.plot([0, cap], [0, cap], ls="--", lw=1, color="#8391a2", label="1:1 line")
    bx.scatter(xx, yy, s=9, alpha=.25, linewidths=0, color="#006c72", rasterized=True)
    bx.set(title="B   Lahore: product vs. monitor", xlabel="OpenAQ daily PM₂.₅ (µg/m³)",
           ylabel="World Bank daily PM₂.₅ (µg/m³)", xlim=(0, cap), ylim=(0, cap))
    bx.text(.03, .95, f"{len(ground):,} matched days", transform=bx.transAxes, va="top", color="#455665")
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"verified_skill_and_lahore.{ext}", facecolor="white")
    plt.close(fig)

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(8.0, 3.8), layout="constrained", width_ratios=(1.05, 1.2))
    ax.set(xlim=(69.9, 75.0), ylim=(28, 34.18), xlabel="Longitude (°E)", ylabel="Latitude (°N)",
           xticks=[70, 71, 72, 73, 74, 75], yticks=[28, 29, 30, 31, 32, 33, 34])
    ax.set_aspect(1.12)
    ax.grid(color="#e3e8eb", alpha=.9)
    bx.set_axis_off()
    groups = [("North Punjab", "#436a9a", "s"), ("Central Punjab", "#a95420", "o"), ("South Punjab", "#007977", "D")]
    for i, (region, color, marker) in enumerate(groups):
        group = cities.loc[cities.subregion.eq(region)]
        ax.scatter(group.longitude, group.latitude, marker=marker, color=color, s=37,
                   edgecolor="white", linewidth=.6, zorder=3)
        y = [.97, .79, .37][i]
        bx.scatter(.018, y-.015, transform=bx.transAxes, marker=marker, s=34, color=color)
        bx.text(.075, y, f"{region}  ·  {len(group)}", transform=bx.transAxes, va="top", color=color, weight="bold")
        text = fill(", ".join(sorted(group.city_display)), width=37)
        bx.text(.075, y-.073, text, transform=bx.transAxes, va="top", color="#263640", fontsize=9.4, linespacing=1.35)
    ax.scatter([74.33589], [31.560078], marker="*", s=154, facecolor="#234552", edgecolor="white", lw=.6, zorder=4)
    ax.annotate("Lahore", (74.33589, 31.560078), xytext=(-50, -16), textcoords="offset points",
                color="#234552", fontsize=9, arrowprops={"arrowstyle": "-", "color": "#667c89", "linewidth": .7})
    bx.scatter(.018, .075, transform=bx.transAxes, marker="*", s=90, color="#234552")
    bx.text(.075, .075, "Lahore OpenAQ monitor", transform=bx.transAxes, va="center", fontsize=9.4, color="#263640")
    fig.savefig(HERE / "study_area.pdf", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--replay-bundles", action="store_true")
    ap.add_argument("--world-bank-zip", type=Path)
    args = ap.parse_args()
    pm = pd.read_csv(DATA / "punjab_pm25_daily.csv.gz")
    panel = pd.read_parquet(DATA / "punjab_multihorizon_v2.parquet")
    v2 = pd.read_parquet(DATA / "v2_pm25_predictions_val_test.parquet")
    v1 = pd.read_parquet(DATA / "pm25_predictions_val_test.parquet")
    benchmark = pd.read_csv(ROOT / "reports" / "v2_pm25_benchmark_metrics.csv")
    interval = json.loads((ROOT / "models" / "v2" / "pm25" / "uncertainty_v2.json").read_text())
    master = pd.read_parquet(DATA / "punjab_daily_master.parquet", columns=["hours_count", "date", "pm25", "location_id"])
    merged = v2.merge(v1[KEY + ["actual_pm25", "pred_Persistence", "pred_Ensemble"]], on=KEY,
                      validate="1:1", suffixes=("", "_v1"))
    assert len(merged) == len(v1) == len(v2)
    np.testing.assert_array_equal(merged.actual_pm25, merged.actual_pm25_v1)
    np.testing.assert_array_equal(merged.pred_Persistence, merged.pred_Persistence_v1)
    assert (pd.to_datetime(merged.target_date) - pd.to_datetime(merged.date)).dt.days.eq(merged.horizon_days).all()
    bounds = panel.groupby("split").date.agg(["min", "max", "size"]).to_dict("index")
    missing = pd.date_range(pm.date.min(), pm.date.max()).difference(pd.DatetimeIndex(pm.date.unique()))
    assert missing.is_month_end.all() and pm.groupby("date").size().eq(20).all()
    assert not pm.duplicated(["location_id", "date"]).any()
    assert (np.isfinite(pm.pm25) & pm.pm25.ge(0)).all()
    output = dict(split_bounds=bounds, pm_source_rows=len(pm), n_missing_month_ends=len(missing),
                  era5_complete_days=int(master.hours_count.eq(24).sum()), weather=weather_results(panel))
    if args.world_bank_zip:
        output["source_zip_check"] = check_archive(args.world_bank_zip, pm)

    aq = pd.read_csv(DATA / "lahore_openaq_daily.csv.gz")
    aq = aq[aq.valid_hours.ge(18)][["date", "openaq_pm25_mean"]]
    output["station_raw_check"] = verify_station(aq)
    ground = pm.loc[pm.city.eq("Lahore"), ["date", "pm25"]].merge(aq, on="date", validate="1:1")
    output["ground_product"] = summary(ground.openaq_pm25_mean, ground.pm25)
    output["ground_product"].update(dict(start=ground.date.min(), end=ground.date.max(),
                                         monitor_mean=ground.openaq_pm25_mean.mean(), product_mean=ground.pm25.mean()))
    train_monthly = (pm.loc[pm.date.le(bounds["train"]["max"])].assign(month=lambda x: x.date.str[5:7])
                     .groupby(["location_id", "month"]).pm25.mean())
    results = {}
    for h in HORIZONS:
        target = f"target_pm25_h{h}"
        assert panel.loc[panel.split.eq("train"), f"target_date_h{h}"].max() < bounds["validation"]["min"]
        assert panel.loc[panel.split.eq("validation"), f"target_date_h{h}"].max() < bounds["test"]["min"]
        v = merged.loc[merged.horizon_days.eq(h)].copy()
        tr = panel.loc[panel.split.eq("train") & panel.pm25_t0.notna() & panel[target].notna()]
        pm_only = [
            "pm25_t0", "pm25_t1", "pm25_t2", "pm25_t3", "pm25_t6", "pm25_t7", "log1p_pm25_t0",
            "pm25_ewm_3d", "pm25_ewm_7d", "pm25_roll_mean_3d", "pm25_roll_mean_7d",
            "pm25_roll_mean_14d", "pm25_roll_min_7d", "pm25_roll_std_7d", "pm25_roll_max_7d",
            "pm25_diff_1d", "pm25_diff_3d", "pm25_momentum_ratio", "latitude", "longitude", "elevation_m",
            *[f"target_h{h}_{k}" for k in ("month_sin", "month_cos", "doy_sin", "doy_cos", "dow_sin",
                                          "dow_cos", "is_weekend", "season_id")],
        ]
        g = v.loc[v.split.eq("test")].copy()
        matched = g[["location_id", "date"]].merge(panel, validate="1:1", on=["location_id", "date"], sort=False)
        np.testing.assert_allclose(matched[target], g.actual_pm25, rtol=0, atol=1e-10)
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                                          min_samples_leaf=30, l2_regularization=5., random_state=2026)
        with threadpool_limits(limits=4):
            m.fit(tr[pm_only], tr[target])
            g["pm_only"] = m.predict(matched[pm_only]).clip(min=0)
        month_idx = pd.MultiIndex.from_arrays([g.location_id, g.target_date.str[5:7]])
        g["monthly_climatology"] = train_monthly.reindex(month_idx).to_numpy()

        pm_replay = {}
        if args.replay_bundles:
            from upgrade_accuracy_pipeline import build_v2_feature_matrix
            bundle_file = ROOT / "models" / "v2" / "pm25" / f"v2_champion_bundle_h{h}.pkl"
            with bundle_file.open("rb") as f:
                bundle = pickle.load(f)  # deliberately opt-in for locally trained, trusted files
            X, chosen = build_v2_feature_matrix(matched, h, weather_mode="gfs_cal")
            assert chosen == bundle["features"]
            def infer(features):
                estimate = np.zeros(len(features))
                for name, weight in bundle["weights"].items():
                    art = bundle["models"][name]
                    p = art["model"].predict(features)
                    if art.get("log_target", False):
                        p = np.expm1(p) * art["smear"]
                    estimate += weight * np.clip(p, 0, None)
                return estimate
            with threadpool_limits(limits=4):
                same = infer(X)
                np.testing.assert_allclose(same, g.pred_V2_Ensemble, rtol=1e-6, atol=1e-5)
                flat = X.copy()
                mu = train_monthly.reindex(pd.MultiIndex.from_arrays([g.location_id, g.date.str[5:7]])).to_numpy()
                for name in pm_only[:18]:
                    flat[name] = (np.log1p(mu) if name.startswith("log1p") else 0.
                                  if name.startswith("pm25_diff") or name.startswith("pm25_roll_std") else
                                  1. if name == "pm25_momentum_ratio" else mu)
                g["flat_history"] = infer(flat)
            pm_replay = dict(n_features=len(chosen), maximum_absolute_error=float(np.max(abs(same - g.pred_V2_Ensemble))))

        y, p = g.actual_pm25, g.pred_V2_Ensemble
        cols = ["pred_Persistence", "pred_Ensemble", "pred_V2_Ensemble", "monthly_climatology", "pm_only"]
        if "flat_history" in g:
            cols.append("flat_history")
        point = {col: summary(y, g[col]) for col in cols}
        regimes = benchmark.query("horizon_days == @h and model == 'Ensemble'").pivot(
            index="regime", columns="split", values="rmse").to_dict("index")
        np.testing.assert_allclose(point["pred_V2_Ensemble"]["rmse"], regimes[interval[f"h{h}"]["selected_regime"]]["test"], atol=.0006)
        intervals = {level: interval[f"h{h}"][f"conformal_{level}pct_halfwidth"] for level in (80, 90)}
        g["month"] = g.target_date.str[5:7].astype(int)
        g["season"] = np.select([g.month.le(2), g.month.le(6)], ["Jan-Feb", "Mar-Jun"], default="Jul-Aug")
        g["err"] = (p-y).abs()
        coverage = {label: dict(n=len(s), mean=float(s.actual_pm25.mean()),
                                rmse=summary(s.actual_pm25, s.pred_V2_Ensemble)["rmse"],
                                **{f"c{level}": float(s.err.le(q).mean()) for level, q in intervals.items()})
                    for label, s in [("overall", g), *g.groupby("season"), ("very_unhealthy_plus", g.loc[categories(y) >= 4])]}
        category_gap = abs(categories(y) - categories(p))
        g_lahore = v.loc[v.city.eq("Lahore")].merge(aq.rename(columns={"date": "target_date"}), on="target_date")
        assert g_lahore.split.eq("validation").all()
        station = dict(n=len(g_lahore), start=g_lahore.target_date.min(), end=g_lahore.target_date.max(),
                       **{col: summary(g_lahore.openaq_pm25_mean, g_lahore[col])
                          for col in ["actual_pm25", "pred_V2_Ensemble", "pred_Ensemble", "pred_Persistence"]})
        city_skill = {name: 1 - summary(s.actual_pm25, s.pred_V2_Ensemble)["rmse"] /
                      summary(s.actual_pm25, s.pred_Persistence)["rmse"] for name, s in g.groupby("city")}
        results[h] = dict(
            train_n=len(tr), validation_n=int(v.split.eq("validation").sum()), test_n=len(g),
            archived_weighted_train_n=int(tr[f"gfs_cal_temp_mean_c_h{h}"].notna().sum()),
            point=point, regimes=regimes, replay=pm_replay, city_skill=city_skill, interval_halfwidth=intervals,
            coverage=coverage, aqi=dict(exact=float((category_gap == 0).mean()), within_one=float((category_gap <= 1).mean()),
                                       very_unhealthy_plus=event(y, p, 4), hazardous=event(y, p, 5),
                                       persistence_event=event(y, g.pred_Persistence, 4)),
            ground=station, bootstrap={key: paired_blocks(g, key, h) for key in ["pred_Persistence", "pm_only"]},
        )
    output["horizons"] = results
    (HERE / "audit_results.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    draw_figures(results, ground, pd.read_csv(DATA / "punjab_cities_reference.csv"))
    print("Verified saved predictions and wrote audit_results.json and the manuscript figures.")


if __name__ == "__main__":
    main()
