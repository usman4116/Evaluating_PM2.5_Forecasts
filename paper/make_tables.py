"""Build manuscript table rows from the archived evidence; no model refitting."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "dashboard"))
from evidence import (BREAKPOINT_TENTHS, CITIES, ENSEMBLE, HORIZONS, LGBM_GFS, LGBM_HISTORY,
                      MONTH_MEDIAN, OBS, PERSIST, ROOT, WB, score, station_interval, subset)

AUDIT = ROOT / "reports/seven_city_monitor_check"
SCORES = HERE / "latex/verified_results.tex"


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def count(x):
    return f"{x:,}"


def dec(x):
    return f"{x:.2f}"


def pct(x):
    return f"{x:.1f}\\%"


def ci(bounds, precision=2):
    lo, hi = bounds
    return f"$[{lo:+.{precision}f},{hi:+.{precision}f}]$"


def rows(name, values):
    body = "\n".join(" & ".join(line) + r" \\" if not isinstance(line, str) else line for line in values)
    return "\\newcommand{\\" + name + "}{%\n" + body + "\n}\n"


def paired_category_gap(cases):
    def band(column):
        return np.searchsorted(BREAKPOINT_TENTHS, np.floor(10 * cases[column]), side="right")

    wb, monitor, forecast = (band(c) for c in (WB, OBS, ENSEMBLE))
    same_wb = forecast == wb
    same_monitor = forecast == monitor
    gap = same_wb.astype(int) - same_monitor.astype(int)
    grouped = cases.assign(gap=gap).groupby("target_date").gap.agg(["sum", "size"])
    dates = pd.date_range(grouped.index.min(), grouped.index.max())
    daily = grouped.reindex(dates, fill_value=0).to_numpy()
    bounds = {}
    for k in (7, 14, 21):
        n = len(daily)
        rng = np.random.default_rng(3100 + int(cases.horizon_days.iloc[0]) + k)
        starts = rng.integers(0, n-k+1, size=(4000, (n+k-1)//k))
        sample = (starts[..., None] + np.arange(k)).reshape(4000, -1)[:, :n]
        d, sizes = daily[sample].sum(axis=1).T
        keep = sizes > 0
        bounds[str(k)] = np.percentile(100*d[keep]/sizes[keep], [2.5, 97.5]).tolist()
    return {"pp": float(100*gap.mean()), "intervals": bounds,
            "both": int((same_wb & same_monitor).sum()),
            "wb_only": int((same_wb & ~same_monitor).sum()),
            "monitor_only": int((~same_wb & same_monitor).sum()),
            "neither": int((~same_wb & ~same_monitor).sum()),
            "references_agree": int((monitor == wb).sum())}


def main():
    original = load(ROOT / "reports/manuscript_revision/audit_results.json")
    audit = load(AUDIT / "results.json")
    station = load(ROOT / "reports/station_smog_season/results.json")
    matched = pd.read_parquet(AUDIT / "matched_forecasts.parquet")
    original_rows = pd.read_parquet(ROOT / "data/processed/v2_pm25_predictions_val_test.parquet")
    lead = [str(h) for h in HORIZONS]
    p = [original["horizons"][h] for h in lead]
    a = [audit["primary"]["pooled"]["horizons"][h] for h in lead]
    b = [station["by_horizon"][h] for h in lead]
    s = [v["pooled"] for v in b]
    compared = []
    for h, parent, ground in zip(HORIZONS, p, a, strict=True):
        cases = subset(matched, h)
        assert len(cases) == ground["matched"] and not cases.duplicated(["city", "target_date"]).any()
        for ref, saved in [(WB, ground["ensemble_against_wb_on_observation_matched_rows"]),
                           (OBS, ground["metrics"][ENSEMBLE])]:
            got = score(cases, ENSEMBLE, ref)
            assert np.isclose(got.category_pct, saved["exact_category_pct"])
        t = original_rows.loc[original_rows.split.eq("test") & original_rows.horizon_days.eq(h)]
        assert len(t) == parent["test_n"]
        for model in ("pred_V2_Ensemble", "pred_Persistence"):
            assert np.isclose(score(t, model, "actual_pm25").rmse, parent["point"][model]["rmse"])
        compared.append(paired_category_gap(cases))

    out = "% Rebuild with paper/make_tables.py. No manual edits.\n"
    cov = []
    for city in (*CITIES, "pooled"):
        c = audit["primary"][city]
        d = s[0] if city == "pooled" else b[0]["cities"][city]
        v = c["horizons"]["1"]
        if city == "pooled":
            cov.append(r"\midrule")
        cov.append(("Total" if city == "pooled" else city, count(c["stations_used"]),
                    count(v["available_forecasts"]), count(v["matched"]), count(d["stations"]),
                    count(d["station_days"])))
    out += rows("CityCoverageRows", cov)

    counts = [(label, *(count(v[k]) for v in p)) for label, k in
              [("Product training", "train_n"), ("Product validation", "validation_n"),
               ("Product test", "test_n")]]
    counts += [r"\midrule", ("Station training", *(count(v["training_pairs"]) for v in b)),
               ("Station test", *(count(v["station_days"]) for v in s))]
    out += rows("SplitRows", counts)

    prod = [(label, *(dec(v["point"][model]["rmse"]) for v in p)) for label, model in
            [("City-month climatology", "monthly_climatology"), ("Product persistence", "pred_Persistence"),
             ("Pollution history + context", "pm_only")]]
    for label, model in [
        ("Statistical weather", "v2_Stage1_10Var"), ("GFS hybrid, unweighted", "v2_Archived_GFS_Coupled"),
        ("GFS hybrid, weighted", "v2_Archived_GFS_Weighted"),
    ]:
        prod.append((label, *(dec(v["regimes"][model]["test"]) for v in p)))
    prod += [r"\midrule", ("Weighted GFS MAE", *(dec(v["point"]["pred_V2_Ensemble"]["mae"]) for v in p)),
             ("RMSE gain vs. persistence", *(pct(100*(1-v["point"]["pred_V2_Ensemble"]["rmse"]
                                                          / v["point"]["pred_Persistence"]["rmse"])) for v in p)),
             ("RMSE diff. vs. history",
              *(ci(v["bootstrap"]["pm_only"]["14"]) for v in p))]
    out += rows("ProductScores", prod)

    ground = [("Matched city-days", *(count(v["matched"]) for v in a)),
              ("Modeled agreement",
               *(pct(v["ensemble_against_wb_on_observation_matched_rows"]["exact_category_pct"]) for v in a)),
              ("Measured agreement", *(pct(v["metrics"][ENSEMBLE]["exact_category_pct"]) for v in a)),
              ("Gap (percentage points)", *(f'{v["pp"]:.1f}' for v in compared)),
              ("Ensemble MAE", *(dec(v["metrics"][ENSEMBLE]["mae"]) for v in a)),
              ("Ensemble RMSE", *(dec(v["metrics"][ENSEMBLE]["rmse"]) for v in a)),
              ("Same-day product RMSE", *(dec(v["metrics"][WB]["rmse"]) for v in a))]
    ground += [r"\midrule", ("Common-station city-days", *(count(v["paired_count"]) for v in a)),
               ("Ensemble MAE", *(dec(v["paired_metrics"][ENSEMBLE]["mae"]) for v in a)),
               ("Observed persistence MAE", *(dec(v["paired_metrics"]["observed_reference_pm25"]["mae"]) for v in a)),
               ("RMSE diff. vs. persistence",
                *(ci(v["ensemble_vs_observed_persistence_rmse_diff_interval"]) for v in a))]
    out += rows("GroundScores", ground)

    period = [("Matched station-days", *(count(v["station_days"]) for v in s)),
              r"\midrule" + "\n" + r"\multicolumn{4}{@{}l}{\textit{Mean absolute error (\UG{})}} \\"]
    period += [(label, *(dec(v[model]["mae"]) for v in s)) for label, model in
               [("Station-month median", MONTH_MEDIAN), ("Observed persistence", PERSIST),
                ("LightGBM: history", LGBM_HISTORY), ("LightGBM: history and GFS", LGBM_GFS)]]
    period.append(("MAE difference interval", *(ci(station_interval({"station_stats": station}, h))
                                                        for h in HORIZONS)))
    period += [r"\midrule" + "\n" + r"\multicolumn{4}{@{}l}{\textit{Exact category agreement}} \\",
               ("Observed persistence", *(pct(v[PERSIST]["exact_category_pct"]) for v in s)),
               ("LightGBM: history and GFS", *(pct(v[LGBM_GFS]["exact_category_pct"]) for v in s))]
    out += rows("StationScores", period)

    severe = []
    for i, h in enumerate(HORIZONS):
        for j, (panel, metric) in enumerate([("A: frozen ensemble", a[i]["metrics"][ENSEMBLE]),
                                             ("B: observed persistence", s[i][PERSIST]),
                                             ("B: LightGBM with GFS", s[i][LGBM_GFS])]):
            severe.append((str(h) if j == 0 else "", panel, count(metric["severe_days"]),
                           count(metric["severe_hits"]), count(metric["severe_days"]-metric["severe_hits"]),
                           count(metric["severe_false_alarms"])))
        if h != HORIZONS[-1]:
            severe.append(r"\addlinespace")
    out += rows("SevereRows", severe)
    next_day = compared[0]
    out += "\\newcommand{\\NextAgreementCI}{" + ci(next_day["intervals"]["14"], 1) + "}\n"
    for latex, key in [("BothReferences", "both"), ("ModeledOnly", "wb_only"),
                       ("GroundOnly", "monitor_only"), ("NeitherReference", "neither")]:
        out += "\\newcommand{\\" + latex + "}{" + count(next_day[key]) + "}\n"
    SCORES.write_text(out, encoding="utf-8")
    (ROOT / "reports/manuscript_revision/matched_category_comparison.json").write_text(
        json.dumps(dict(zip(lead, compared, strict=True)), indent=2) + "\n")


if __name__ == "__main__":
    main()
