"""Read and score the frozen study data. No model fits or network requests."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AUDIT_DIR = ROOT / "reports/seven_city_monitor_check"
STATION_DIR = ROOT / "reports/station_smog_season"

HORIZONS = (1, 3, 7)
CITIES = ("Lahore", "Faisalabad", "Rawalpindi", "Gujranwala", "Multan", "Sargodha", "Sialkot")
ALL = "All seven cities"
ALL_SITES = "All eligible stations"
OBS = "observed_target_pm25"
WB = "world_bank_target_pm25"
ENSEMBLE = "ensemble_pm25"
COMMON_BASE = "observed_reference_pm25"
LGBM_GFS = "station_gfs_lgbm"
LGBM_HISTORY = "station_history_lgbm"
PERSIST = "station_persistence"
MONTH_MEDIAN = "station_month_median"
BREAKPOINT_TENTHS = (91, 355, 555, 1255, 2255)
SEVERE = 125.5
UNITS = "µg/m³"


@dataclass(frozen=True)
class Score:
    n: int
    mae: float
    rmse: float
    category_pct: float
    severe_n: int
    hits: int
    misses: int
    false_alarms: int


def score(frame, prediction, reference=OBS):
    """Use the paper's exact concentration-category breaks, truncated to tenths."""
    if frame.empty:
        return None
    pred = frame[prediction].to_numpy(dtype=float)
    truth = frame[reference].to_numpy(dtype=float)
    if not (np.isfinite(pred).all() and np.isfinite(truth).all()):
        raise ValueError("Scoring requires finite values for every matched row.")
    model_cat = np.searchsorted(BREAKPOINT_TENTHS, np.floor(pred * 10), side="right")
    true_cat = np.searchsorted(BREAKPOINT_TENTHS, np.floor(truth * 10), side="right")
    is_severe, predicts_severe = true_cat >= 4, model_cat >= 4
    error = pred - truth
    return Score(
        n=len(frame), mae=float(np.mean(np.abs(error))), rmse=float(np.sqrt(np.mean(error**2))),
        category_pct=float(np.mean(model_cat == true_cat) * 100),
        severe_n=int(is_severe.sum()), hits=int((is_severe & predicts_severe).sum()),
        misses=int((is_severe & ~predicts_severe).sum()),
        false_alarms=int((~is_severe & predicts_severe).sum()),
    )


def subset(frame, lead, city=ALL, site=ALL_SITES):
    keep = frame.horizon_days.eq(lead)
    if city != ALL:
        keep &= frame.city.eq(city)
    if site != ALL_SITES:
        keep &= frame.station_id.eq(site)
    return frame.loc[keep]


def load_evidence():
    station = pd.read_parquet(STATION_DIR / "test_predictions.parquet")
    names = {r["station_id"]: r["station_name"]
             for r in json.loads((STATION_DIR / "station_coverage.json").read_text(encoding="utf-8"))}
    station["Station"] = station["station_id"].map(names).fillna(station["station_id"])
    return {
        "city": pd.read_parquet(AUDIT_DIR / "matched_forecasts.parquet"),
        "common": pd.read_parquet(AUDIT_DIR / "paired_persistence_forecasts.parquet"),
        "station": station,
        "station_stats": json.loads((STATION_DIR / "results.json").read_text(encoding="utf-8")),
    }


def station_interval(data, lead):
    key = f"{LGBM_GFS}_minus_{PERSIST}"
    return data["station_stats"]["by_horizon"][str(lead)]["mae_difference_intervals"][key]["14"]
