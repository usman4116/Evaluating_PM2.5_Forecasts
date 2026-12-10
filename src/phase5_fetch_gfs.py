"""Phase 5: Fetch live 7-day NOAA GFS 0.25-deg future weather forecasts for Punjab.

Connects to both:
1. Open-Meteo NOAA GFS endpoint (`api.open-meteo.com/v1/gfs`) for 8-day hourly weather
   forecasts aligned to Asia/Karachi civil days and identical variable semantics as ERA5.
2. NOAA NOMADS (`nomads.ncep.noaa.gov`) status & latest 0.25-deg cycle check so direct
   GRIB2 metadata / cycle availability is transparently audited.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import re
import time
import numpy as np
import pandas as pd
import http_client as requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "gfs"
OUT_DAILY = PROJECT_ROOT / "data" / "processed" / "punjab_gfs_forecast_daily.csv"
STATUS_JSON = PROJECT_ROOT / "reports" / "phase5_gfs_status.json"

HOURLY_VARS = [
    "temperature_2m",
    "dew_point_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "pressure_msl",
    "surface_pressure",
    "shortwave_radiation",
]


def inspect_nomads_gfs() -> dict:
    try:
        r = requests.get("https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/", timeout=15)
        days = sorted(set(re.findall(r"gfs\.(\d{8})/", r.text)))
        latest_day = days[-1] if days else None
        cycles = []
        if latest_day:
            r2 = requests.get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/gfs/prod/gfs.{latest_day}/", timeout=15)
            cycles = sorted(set(re.findall(r'href="(\d{2})/"', r2.text)))
        return {
            "nomads_reachable": True,
            "http_status": int(r.status_code),
            "latest_gfs_date_utc": latest_day,
            "available_cycles_utc": cycles,
            "filter_endpoint_status": int(
                requests.head("https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl", timeout=10).status_code
            ),
        }
    except Exception as exc:
        return {"nomads_reachable": False, "error": str(exc)}


def fetch_gfs_forecasts() -> tuple[pd.DataFrame, dict]:
    ref = pd.read_csv(CITY_REF)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Batch coordinates cleanly in Open-Meteo GFS call (20 cities fits in single request)
    lats = ",".join(f"{v:.6f}" for v in ref["latitude"])
    lons = ",".join(f"{v:.6f}" for v in ref["longitude"])
    url = "https://api.open-meteo.com/v1/gfs"
    params = {
        "latitude": lats,
        "longitude": lons,
        "hourly": ",".join(HOURLY_VARS),
        "forecast_days": 9,
        "wind_speed_unit": "ms",
        "timezone": "Asia/Karachi",
    }
    resp = requests.get(url, params=params, timeout=45)
    resp.raise_for_status()
    payloads = resp.json()
    if isinstance(payloads, dict):
        payloads = [payloads]

    fetched_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    raw_file = RAW_DIR / f"punjab_gfs_{fetched_ts}.json"
    raw_file.write_text(json.dumps(payloads))

    frames = []
    for idx, city_row in ref.iterrows():
        p = payloads[idx]
        hdf = pd.DataFrame(p["hourly"])
        hdf["date"] = hdf["time"].str.slice(0, 10)
        for v in HOURLY_VARS:
            hdf[v] = pd.to_numeric(hdf[v], errors="coerce")

        wd_rad = np.deg2rad(hdf["wind_direction_10m"].to_numpy())
        ws = hdf["wind_speed_10m"].to_numpy()
        hdf["u10_ms"] = -ws * np.sin(wd_rad)
        hdf["v10_ms"] = -ws * np.cos(wd_rad)

        daily = hdf.groupby("date", as_index=False).agg(
            hours_count=("time", "count"),
            temp_mean_c=("temperature_2m", "mean"),
            temp_min_c=("temperature_2m", "min"),
            temp_max_c=("temperature_2m", "max"),
            dewpoint_mean_c=("dew_point_2m", "mean"),
            rh_mean_pct=("relative_humidity_2m", "mean"),
            rh_max_pct=("relative_humidity_2m", "max"),
            rain_sum_mm=("precipitation", "sum"),
            rain_hours=("precipitation", lambda s: int((s > 0.1).sum())),
            wind_speed_mean_ms=("wind_speed_10m", "mean"),
            wind_speed_max_ms=("wind_speed_10m", "max"),
            u10_mean_ms=("u10_ms", "mean"),
            v10_mean_ms=("v10_ms", "mean"),
            pressure_msl_mean_hpa=("pressure_msl", "mean"),
            surface_pressure_mean_hpa=("surface_pressure", "mean"),
            shortwave_radiation_mean_wm2=("shortwave_radiation", "mean"),
        )
        daily["wind_speed_mean_kmh"] = daily["wind_speed_mean_ms"] * 3.6
        daily["wind_dir_vec_deg"] = (np.rad2deg(np.arctan2(-daily["u10_mean_ms"], -daily["v10_mean_ms"])) + 360.0) % 360.0
        daily.insert(0, "location_id", city_row["location_id"])
        daily.insert(1, "city", city_row["city_display"])
        daily["gfs_grid_latitude"] = float(p.get("latitude", np.nan))
        daily["gfs_grid_longitude"] = float(p.get("longitude", np.nan))
        frames.append(daily)

    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DAILY, index=False)

    meta = {
        "fetched_utc": fetched_ts,
        "raw_snapshot": str(raw_file),
        "rows": int(len(df)),
        "cities": int(df["city"].nunique()),
        "forecast_dates": sorted(df["date"].unique().tolist()),
    }
    return df, meta


def main():
    nomads_info = inspect_nomads_gfs()
    gfs_df, gfs_meta = fetch_gfs_forecasts()

    status = {
        "phase": "Phase 5: NOAA GFS 0.25-deg Future Weather Integration",
        "nomads_direct_check": nomads_info,
        "open_meteo_gfs_fetch": gfs_meta,
        "backtest_note": (
            "Live NOAA GFS supplies forward 1d/3d/7d weather inputs for operational inference. "
            "Because historical daily GFS forecast archives are not bundled locally, historical 2018-2026 "
            "backtests explicitly evaluate both predicted future weather (Stage 1 model) and retrospective ERA5 weather."
        ),
    }
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATUS_JSON.write_text(json.dumps(status, indent=2) + "\n")
    print(f"NOAA NOMADS GFS check: reachable={nomads_info.get('nomads_reachable')}, latest={nomads_info.get('latest_gfs_date_utc')}, cycles={nomads_info.get('available_cycles_utc')}")
    print(f"Fetched live GFS forecast rows: {len(gfs_df)} spanning {gfs_meta['forecast_dates'][0]}..{gfs_meta['forecast_dates'][-1]}")


if __name__ == "__main__":
    main()
