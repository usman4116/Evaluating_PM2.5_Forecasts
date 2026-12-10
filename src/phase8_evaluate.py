"""Phase 8: Comprehensive Chronological Evaluation & Independent Validation Audit.

Reads validation/test predictions from Phase 7 and produces:
  1. Horizon-by-model summary tables (Persistence, LinearRegression, RandomForest,
     XGBoost, LightGBM, LSTM, GRU, Ensemble, plus ERA5 Oracle Ablation) on 2025 Val and 2026 Test.
  2. Per-city test metrics across all 20 Punjab cities for h in {1, 3, 7} days ahead.
  3. Seasonal test performance breakdown (Winter Smog Jan-Feb, Dry Pre-Monsoon Mar-Jun, Monsoon Jul-Aug).
  4. Independent Lahore Ground-Truth Evaluation against US Diplomatic Post OpenAQ
     reference monitor observations (covering overlapping 2025 validation days).
  5. Weather forecast verification table across all 5 meteorological variables and 3 horizons.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

PREDS_PATH = DATA_DIR / "pm25_predictions_val_test.parquet"
OPENAQ_LAHORE = DATA_DIR / "lahore_openaq_daily.csv.gz"
WEATHER_METRICS = REPORTS_DIR / "weather_benchmark_metrics.csv"
PM25_METRICS = REPORTS_DIR / "pm25_benchmark_metrics.csv"


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    r = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 1 and np.std(yt) > 0 and np.std(yp) > 0 else 0.0
    return {"n": int(len(yt)), "mae": round(mae, 3), "rmse": round(rmse, 3), "r2": round(r2, 4), "pearson_r": round(r, 4)}


def main():
    preds = pd.read_parquet(PREDS_PATH)
    pm_summary = pd.read_csv(PM25_METRICS)
    w_summary = pd.read_csv(WEATHER_METRICS)

    model_cols = [c for c in preds.columns if c.startswith("pred_")]

    # 1. Per-city Held-Out 2026 Test Metrics
    test_preds = preds[preds["split"] == "test"].copy()
    city_rows = []
    for (h, city, subreg), grp in test_preds.groupby(["horizon_days", "city", "subregion"]):
        y = grp["actual_pm25"].to_numpy()
        m_pers = calc_metrics(y, grp["pred_Persistence"].to_numpy())
        m_ens = calc_metrics(y, grp["pred_Ensemble"].to_numpy())
        # Determine best individual model per city/horizon
        skill_rmse = round((1.0 - m_ens["rmse"] / m_pers["rmse"]) * 100.0, 2) if m_pers["rmse"] > 0 else 0.0
        skill_mae = round((1.0 - m_ens["mae"] / m_pers["mae"]) * 100.0, 2) if m_pers["mae"] > 0 else 0.0
        city_rows.append(
            {
                "horizon_days": int(h),
                "city": city,
                "subregion": subreg,
                "n": m_ens["n"],
                "persistence_mae": m_pers["mae"],
                "persistence_rmse": m_pers["rmse"],
                "persistence_r2": m_pers["r2"],
                "ensemble_mae": m_ens["mae"],
                "ensemble_rmse": m_ens["rmse"],
                "ensemble_r2": m_ens["r2"],
                "ensemble_pearson_r": m_ens["pearson_r"],
                "mae_skill_vs_persistence_pct": skill_mae,
                "rmse_skill_vs_persistence_pct": skill_rmse,
            }
        )
    city_df = pd.DataFrame(city_rows).sort_values(["horizon_days", "ensemble_mae"])
    city_df.to_csv(REPORTS_DIR / "city_test_metrics_by_horizon.csv", index=False)

    # 2. Seasonal Breakdown on 2026 Held-Out Test Set (by target_date month)
    test_preds["target_month"] = pd.to_datetime(test_preds["target_date"]).dt.month
    test_preds["season_label"] = np.select(
        [test_preds["target_month"].isin([1, 2]), test_preds["target_month"].isin([3, 4, 5, 6])],
        ["Winter (Jan-Feb 2026)", "Pre-Monsoon (Mar-Jun 2026)"],
        default="Monsoon (Jul-Aug 2026)",
    )
    season_rows = []
    for (h, sname), grp in test_preds.groupby(["horizon_days", "season_label"]):
        y = grp["actual_pm25"].to_numpy()
        m_pers = calc_metrics(y, grp["pred_Persistence"].to_numpy())
        m_ens = calc_metrics(y, grp["pred_Ensemble"].to_numpy())
        season_rows.append(
            {
                "horizon_days": int(h),
                "season": sname,
                "n": m_ens["n"],
                "persistence_mae": m_pers["mae"],
                "persistence_rmse": m_pers["rmse"],
                "ensemble_mae": m_ens["mae"],
                "ensemble_rmse": m_ens["rmse"],
                "ensemble_r2": m_ens["r2"],
                "rmse_skill_pct": round((1.0 - m_ens["rmse"] / m_pers["rmse"]) * 100.0, 2),
            }
        )
    season_df = pd.DataFrame(season_rows).sort_values(["horizon_days", "season"])
    season_df.to_csv(REPORTS_DIR / "seasonal_test_metrics.csv", index=False)

    # 3. Independent Lahore Ground-Monitor Validation (OpenAQ Jan-Feb 2025 Validation Overlap)
    openaq = pd.read_csv(OPENAQ_LAHORE)
    openaq_valid = openaq[openaq["meets_75pct_completeness"]][["date", "openaq_pm25_mean"]].rename(columns={"date": "target_date"})
    lhr_preds = preds[preds["city"] == "Lahore"].merge(openaq_valid, on="target_date", how="inner")
    openaq_eval_rows = []
    for h, grp in lhr_preds.groupby("horizon_days"):
        y_oaq = grp["openaq_pm25_mean"].to_numpy()
        m_wb = calc_metrics(y_oaq, grp["actual_pm25"].to_numpy())
        m_ens = calc_metrics(y_oaq, grp["pred_Ensemble"].to_numpy())
        m_pers = calc_metrics(y_oaq, grp["pred_Persistence"].to_numpy())
        openaq_eval_rows.append(
            {
                "horizon_days": int(h),
                "overlapping_days": int(len(grp)),
                "date_min": str(grp["target_date"].min()),
                "date_max": str(grp["target_date"].max()),
                "openaq_mean": round(float(y_oaq.mean()), 2),
                "wb_target_mean": round(float(grp["actual_pm25"].mean()), 2),
                "ensemble_pred_mean": round(float(grp["pred_Ensemble"].mean()), 2),
                "wb_vs_openaq_pearson_r": m_wb["pearson_r"],
                "ensemble_vs_openaq_pearson_r": m_ens["pearson_r"],
                "persistence_vs_openaq_pearson_r": m_pers["pearson_r"],
                "ensemble_vs_openaq_mae": m_ens["mae"],
                "wb_vs_openaq_mae": m_wb["mae"],
            }
        )
    openaq_eval_df = pd.DataFrame(openaq_eval_rows)
    openaq_eval_df.to_csv(REPORTS_DIR / "openaq_lahore_forecast_evaluation.csv", index=False)

    # 4. Summarize final test winners per horizon & weather test winners
    best_weather = (
        w_summary[w_summary["split"] == "validation"]
        .sort_values(["horizon_days", "target", "mae"])
        .groupby(["horizon_days", "target"], as_index=False)
        .first()[["horizon_days", "target", "model"]]
        .rename(columns={"model": "val_selected_model"})
    )
    weather_test = w_summary[w_summary["split"] == "test"].merge(best_weather, on=["horizon_days", "target"])
    weather_winners_test = weather_test[weather_test["model"] == weather_test["val_selected_model"]].copy()
    weather_pers_test = w_summary[(w_summary["split"] == "test") & (w_summary["model"] == "Persistence")][["horizon_days", "target", "mae", "rmse"]].rename(
        columns={"mae": "persistence_mae", "rmse": "persistence_rmse"}
    )
    weather_report = weather_winners_test.merge(weather_pers_test, on=["horizon_days", "target"])
    weather_report["rmse_skill_vs_persistence_pct"] = ((1.0 - weather_report["rmse"] / weather_report["persistence_rmse"]) * 100.0).round(2)
    weather_report.to_csv(REPORTS_DIR / "weather_test_summary.csv", index=False)

    # PM2.5 test table
    pm_test = pm_summary[pm_summary["split"] == "test"].sort_values(["horizon_days", "rmse"]).copy()
    pm_test.to_csv(REPORTS_DIR / "pm25_test_summary.csv", index=False)

    print("\n================ PHASE 8: HELD-OUT 2026 TEST SUMMARY ================")
    print("PM2.5 Multi-Horizon Test Metrics:")
    print(pm_test[["horizon_days", "model", "n", "mae", "rmse", "r2", "pearson_r"]].to_string(index=False))

    print("\nTop Weather Models Held-Out 2026 Test Metrics:")
    print(weather_report[["horizon_days", "target", "val_selected_model", "mae", "rmse", "r2", "persistence_rmse", "rmse_skill_vs_persistence_pct"]].to_string(index=False))

    if len(openaq_eval_df) > 0:
        print("\nIndependent Lahore OpenAQ Reference Validation:")
        print(openaq_eval_df.to_string(index=False))


if __name__ == "__main__":
    main()
