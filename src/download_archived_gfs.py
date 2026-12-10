"""Download genuine archived lead-1d, lead-3d, and lead-7d NOAA GFS forecasts
(2024-02-01 to 2026-08-30) via Open-Meteo's Previous Runs API (`models=gfs_seamless`).

These fields (`*_previous_day1`, `*_previous_day3`, `*_previous_day7`) represent
actual meteorological model runs issued 1, 3, and 7 days BEFORE the target date,
enabling leak-free operational weather-coupled evaluation across Validation (2025)
and Held-Out Test (2026) as well as recent 2024 training overlap.
"""
from pathlib import Path
import gzip
import json
import re
import time
import numpy as np
import pandas as pd
import http_client as requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "gfs_archived_runs"
OUT_DAILY = PROJECT_ROOT / "data" / "processed" / "punjab_archived_gfs_daily.parquet"
AUDIT_JSON = PROJECT_ROOT / "reports" / "phase5b_archived_gfs_audit.json"

START_DATE = "2024-02-01"
END_DATE = "2026-08-30"
LEADS = [1, 3, 7]
VARS_BASE = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "shortwave_radiation",
]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def fetch_city_archived_gfs(lat: float, lon: float, cache_path: Path) -> dict:
    if cache_path.exists():
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            return json.load(f)

    hourly_vars = [f"{v}_previous_day{d}" for d in LEADS for v in VARS_BASE]
    url = "https://previous-runs-api.open-meteo.com/v1/forecast"
    params = {
        "latitude": f"{lat:.6f}",
        "longitude": f"{lon:.6f}",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(hourly_vars),
        "models": "gfs_seamless",
        "wind_speed_unit": "ms",
        "timezone": "Asia/Karachi",
    }

    last_err = None
    for attempt in range(6):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 429:
                wait_s = 35 if attempt == 0 else 65
                print(f"    Rate-limited (429), sleeping {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if "error" in payload and payload["error"]:
                raise RuntimeError(f"API error: {payload}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(cache_path, "wt", encoding="utf-8") as f:
                json.dump(payload, f)
            return payload
        except Exception as exc:
            last_err = exc
            time.sleep(4 * (attempt + 1))

    raise RuntimeError(f"Failed archived GFS for ({lat}, {lon}): {last_err}")


def aggregate_city(city_row: pd.Series, payload: dict) -> pd.DataFrame:
    hdf = pd.DataFrame(payload["hourly"])
    hdf["target_date"] = hdf["time"].str.slice(0, 10)

    out_dates = pd.DataFrame({"target_date": sorted(hdf["target_date"].unique())})
    out_dates.insert(0, "location_id", city_row["location_id"])
    out_dates.insert(1, "city", city_row["city_display"])

    for d in LEADS:
        sub = pd.DataFrame({"target_date": hdf["target_date"]})
        for v in VARS_BASE:
            sub[v] = pd.to_numeric(hdf[f"{v}_previous_day{d}"], errors="coerce")

        wd_rad = np.deg2rad(sub["wind_direction_10m"].to_numpy())
        ws = sub["wind_speed_10m"].to_numpy()
        sub["u10_ms"] = -ws * np.sin(wd_rad)
        sub["v10_ms"] = -ws * np.cos(wd_rad)
        sub["dewpoint_dep"] = sub["temperature_2m"] - sub["dew_point_2m"]

        g = sub.groupby("target_date", as_index=False).agg(
            temp_mean=("temperature_2m", "mean"),
            temp_min=("temperature_2m", "min"),
            temp_max=("temperature_2m", "max"),
            rh_mean=("relative_humidity_2m", "mean"),
            rain_sum=("precipitation", "sum"),
            wind_mean=("wind_speed_10m", "mean"),
            u10_mean=("u10_ms", "mean"),
            v10_mean=("v10_ms", "mean"),
            press_mean=("pressure_msl", "mean"),
            sw_mean=("shortwave_radiation", "mean"),
            dew_dep_mean=("dewpoint_dep", "mean"),
        )
        g[f"gfs_d{d}_temp_diurnal_range_c"] = g["temp_max"] - g["temp_min"]
        rename_map = {
            "temp_mean": f"gfs_d{d}_temp_mean_c",
            "rh_mean": f"gfs_d{d}_rh_mean_pct",
            "rain_sum": f"gfs_d{d}_rain_sum_mm",
            "wind_mean": f"gfs_d{d}_wind_speed_mean_ms",
            "u10_mean": f"gfs_d{d}_u10_mean_ms",
            "v10_mean": f"gfs_d{d}_v10_mean_ms",
            "press_mean": f"gfs_d{d}_pressure_msl_mean_hpa",
            "sw_mean": f"gfs_d{d}_shortwave_radiation_mean_wm2",
            "dew_dep_mean": f"gfs_d{d}_dewpoint_depression_c",
        }
        g = g.drop(columns=["temp_min", "temp_max"]).rename(columns=rename_map)
        out_dates = out_dates.merge(g, on="target_date", how="left")

    return out_dates


def main():
    ref = pd.read_csv(CITY_REF)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)

    frames = []
    for idx, row in ref.iterrows():
        city = row["city_display"]
        cpath = RAW_DIR / f"{slugify(city)}_gfs_prev_{START_DATE}_{END_DATE}.json.gz"
        was_cached = cpath.exists()
        print(f"[{idx+1}/{len(ref)}] Fetching archived +1d/+3d/+7d GFS runs for {city}...", flush=True)
        payload = fetch_city_archived_gfs(float(row["latitude"]), float(row["longitude"]), cpath)
        frames.append(aggregate_city(row, payload))
        if not was_cached:
            time.sleep(2.5)

    full = pd.concat(frames, ignore_index=True).sort_values(["city", "target_date"]).reset_index(drop=True)
    full.to_parquet(OUT_DAILY, index=False)

    # Audit completeness per split year
    yr = full["target_date"].str.slice(0, 4)
    audit = {
        "source": "Open-Meteo Previous Runs API (models=gfs_seamless)",
        "date_range": [START_DATE, END_DATE],
        "rows": int(len(full)),
        "cities": int(full["city"].nunique()),
        "null_counts_val_test_2025_2026": {
            c: int(full.loc[yr.isin(["2025", "2026"]), c].isna().sum())
            for c in full.columns if c.startswith("gfs_d")
        },
        "null_counts_2024": {
            c: int(full.loc[yr == "2024", c].isna().sum())
            for c in full.columns if c.startswith("gfs_d")
        },
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Saved {len(full):,} archived GFS daily rows to {OUT_DAILY}")
    print("2025-2026 nulls total:", sum(audit["null_counts_val_test_2025_2026"].values()))
    print("2024 nulls total:", sum(audit["null_counts_2024"].values()))


if __name__ == "__main__":
    main()
