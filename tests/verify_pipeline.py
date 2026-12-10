"""End-to-End Verification & Testing Suite for Phases 1–9."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aqi_utils import pm25_to_us_epa_aqi
from live_forecast import fetch_live_gfs_with_past14, predict_live_all_cities

DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"


def verify_phases_1_to_6():
    print("=== CHECK 1: PHASES 1–6 DATA & LEAKAGE INVARIANTS ===")
    cities = pd.read_csv(DATA_DIR / "punjab_cities_reference.csv")
    assert len(cities) == 20, f"Expected 20 cities, got {len(cities)}"
    assert (cities["adm1cd_c"] == "PAK006").all()

    pm25 = pd.read_csv(DATA_DIR / "punjab_pm25_daily.csv.gz")
    assert len(pm25) == 20 * 2797, f"Expected 55,940 PM2.5 rows, got {len(pm25)}"
    assert (pm25["pm25"] >= 0).all()

    era5_audit = json.loads((REPORTS_DIR / "phase3_era5_audit.json").read_text())
    assert era5_audit["max_abs_rh_vs_magnus_diff_pct"] < 15.0

    modeling = pd.read_parquet(DATA_DIR / "punjab_multihorizon_dataset.parquet")
    for h in [1, 3, 7]:
        max_tr = modeling.loc[modeling["split"] == "train", f"target_date_h{h}"].max()
        min_va = modeling.loc[modeling["split"] == "validation", "date"].min()
        max_va = modeling.loc[modeling["split"] == "validation", f"target_date_h{h}"].max()
        min_te = modeling.loc[modeling["split"] == "test", "date"].min()
        assert max_tr < min_va, f"Train target overlaps val issue date at h={h}"
        assert max_va < min_te, f"Val target overlaps test issue date at h={h}"
    print("  [PASS] All 20 cities, PM2.5 targets, ERA5 consistency, and chronological purge buffers verified.")


def verify_phases_7_to_8():
    print("\n=== CHECK 2: PHASES 7–8 MODEL OUTPUTS & BENCHMARK COMPLETENESS ===")
    pm_metrics = pd.read_csv(REPORTS_DIR / "pm25_benchmark_metrics.csv")
    w_metrics = pd.read_csv(REPORTS_DIR / "weather_test_summary.csv")
    preds = pd.read_parquet(DATA_DIR / "pm25_predictions_val_test.parquet")

    expected_models = {"Persistence", "LinearRegression", "RandomForest", "XGBoost", "LightGBM", "LSTM", "GRU", "Ensemble"}
    for h in [1, 3, 7]:
        present = set(pm_metrics[(pm_metrics["horizon_days"] == h) & (pm_metrics["split"] == "test")]["model"])
        missing = expected_models - present
        assert not missing, f"Missing models for h={h}: {missing}"

    assert len(w_metrics) == 15, f"Expected 5 weather targets x 3 horizons = 15 rows, got {len(w_metrics)}"
    for col in [c for c in preds.columns if c.startswith("pred_")]:
        assert (preds[col] >= 0.0).all(), f"Negative prediction found in {col}"
    print("  [PASS] All 7 ML model families + Persistence + 5 weather targets x 3 horizons verified.")


def verify_aqi_and_live_gfs():
    print("\n=== CHECK 3: AQI FORMULA & LIVE NOAA GFS FORECAST SMOKE TEST ===")
    assert pm25_to_us_epa_aqi(8.0)["category"] == "Good"
    assert pm25_to_us_epa_aqi(180.0)["category"] == "Very Unhealthy"
    # Official US EPA May 2024 Hazardous range: 225.5 - 325.4 ug/m3 -> 301 - 500
    haz = pm25_to_us_epa_aqi(280.0)
    assert haz["category"] == "Hazardous" and 405 <= haz["aqi"] <= 415, f"Unexpected 2024 EPA AQI at 280 ug/m3: {haz}"
    # Verify legacy 2012 Punjab portal mapping also returned cleanly
    assert haz["aqi_legacy_2012_punjab_portal"] == 330, f"Unexpected legacy AQI: {haz}"

    panel = fetch_live_gfs_with_past14()
    avail_dates = sorted(panel["date"].unique())
    issue_date = avail_dates[14]
    live_preds = predict_live_all_cities(panel, issue_date_str=issue_date)
    assert len(live_preds) == 60, f"Expected 20 cities x 3 horizons = 60 live forecast rows, got {len(live_preds)}"
    assert (live_preds["pred_pm25_ug_m3"] >= 0.0).all()
    print("  [PASS] Live NOAA GFS forecast generated cleanly for all 20 cities x 3 horizons (issue_date={}).".format(issue_date))
    assert (live_preds["model_version"] == "v2_Archived_GFS_Weighted").all(), "Expected V2 model version in live forecasts"
    print(live_preds[live_preds["city"].isin(["Lahore", "Multan", "Rawalpindi", "Faisalabad"])][
        ["city", "horizon_days", "target_date", "pred_pm25_ug_m3", "aqi", "aqi_category", "gfs_temp_c", "gfs_wind_kmh"]
    ].to_string(index=False))


def verify_v2_upgrades():
    print("\n=== CHECK 4: V2 ARCHIVED GFS & LOG-SPACE UPGRADE VERIFICATION ===")
    v1 = pd.read_csv(REPORTS_DIR / "pm25_benchmark_metrics.csv")
    v2 = pd.read_csv(REPORTS_DIR / "v2_pm25_benchmark_metrics.csv")
    v2_preds = pd.read_parquet(DATA_DIR / "v2_pm25_predictions_val_test.parquet")
    assert (v2_preds["pred_V2_Ensemble"] >= 0).all()

    for h in [1, 3, 7]:
        r1 = v1[(v1["horizon_days"] == h) & (v1["split"] == "test") & (~v1["model"].str.contains("Oracle|Persistence"))]["rmse"].min()
        r2 = v2[(v2["horizon_days"] == h) & (v2["split"] == "test") & (v2["regime"] == "v2_Archived_GFS_Weighted") & (v2["model"] == "Ensemble")]["rmse"].iloc[0]
        assert r2 < r1, f"Expected V2 RMSE ({r2}) < V1 Best RMSE ({r1}) at h={h}"
        print(f"  [PASS] h={h}d V2 RMSE {r2:.3f} beats V1 Best {r1:.3f} cleanly.")


def main():
    verify_phases_1_to_6()
    verify_phases_7_to_8()
    verify_aqi_and_live_gfs()
    verify_v2_upgrades()
    print("\nALL END-TO-END VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
