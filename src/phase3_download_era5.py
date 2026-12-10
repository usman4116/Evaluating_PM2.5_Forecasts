"""Phase 3: Download and audit historical ERA5 hourly weather for the 20 Punjab cities.

Fetches hourly ERA5 reanalysis (2018-09-15 to 2026-08-30, Asia/Karachi local time)
via Open-Meteo Historical Weather API (`models=era5`), preserves both requested city
coordinates and returned 0.25-deg grid coordinates, verifies Magnus relative-humidity
consistency against ERA5 relative_humidity_2m, decomposes 10m wind into U/V vectors,
aggregates cleanly to complete 24-hour daily weather records, and emits an audit JSON.
"""
from pathlib import Path
import gzip
import json
import os
import re
import time
import numpy as np
import pandas as pd
import http_client as requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "era5"
OUT_DAILY = PROJECT_ROOT / "data" / "processed" / "punjab_era5_daily.csv.gz"
AUDIT_JSON = PROJECT_ROOT / "reports" / "phase3_era5_audit.json"

START_DATE = "2018-09-15"  # 15 warm-up days prior to 2018-10-01 PM2.5 start
END_DATE = "2026-08-30"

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

DATE_CHUNKS = [
    ("2018-09-15", "2021-12-31"),
    ("2022-01-01", "2024-12-31"),
    ("2025-01-01", "2026-08-30"),
]


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def magnus_rh(temp_c: np.ndarray, dew_c: np.ndarray) -> np.ndarray:
    """Calculate relative humidity (%) from 2m temperature and 2m dewpoint (C)."""
    a, b = 17.625, 243.04
    gamma_td = (a * dew_c) / (b + dew_c)
    gamma_t = (a * temp_c) / (b + temp_c)
    rh = 100.0 * np.exp(gamma_td - gamma_t)
    return np.clip(rh, 0.0, 100.0)


def fetch_chunk(lat: float, lon: float, start_date: str, end_date: str, cache_path: Path) -> dict:
    if cache_path.exists():
        with gzip.open(cache_path, "rt", encoding="utf-8") as f:
            return json.load(f)

    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": f"{lat:.6f}",
        "longitude": f"{lon:.6f}",
        "start_date": start_date,
        "end_date": end_date,
        "hourly": ",".join(HOURLY_VARS),
        "models": "era5",
        "wind_speed_unit": "ms",
        "timezone": "Asia/Karachi",
    }

    last_err = None
    for attempt in range(5):
        try:
            resp = requests.get(url, params=params, timeout=60)
            if resp.status_code == 429:
                wait_s = 12 * (attempt + 1)
                print(f"    Rate-limited (429), sleeping {wait_s}s...", flush=True)
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            payload = resp.json()
            if "error" in payload and payload["error"]:
                raise RuntimeError(f"Open-Meteo API error: {payload}")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(cache_path, "wt", encoding="utf-8") as f:
                json.dump(payload, f)
            return payload
        except Exception as exc:
            last_err = exc
            time.sleep(2.5 * (attempt + 1))

    raise RuntimeError(f"Failed downloading ERA5 chunk {start_date}..{end_date} for ({lat}, {lon}): {last_err}")


def aggregate_city_hourly_to_daily(city_row: pd.Series, chunks_payloads: list[dict]) -> pd.DataFrame:
    frames = []
    grid_lat = None
    grid_lon = None
    elevation_m = None

    for payload in chunks_payloads:
        grid_lat = float(payload.get("latitude", np.nan))
        grid_lon = float(payload.get("longitude", np.nan))
        elevation_m = float(payload.get("elevation", np.nan))
        hdf = pd.DataFrame(payload["hourly"])
        frames.append(hdf)

    hourly = pd.concat(frames, ignore_index=True)
    hourly["date"] = hourly["time"].str.slice(0, 10)
    for v in HOURLY_VARS:
        hourly[v] = pd.to_numeric(hourly[v], errors="coerce")

    # Magnus RH calculation and 10m wind U/V vector decomposition
    hourly["rh_magnus_pct"] = magnus_rh(hourly["temperature_2m"].to_numpy(), hourly["dew_point_2m"].to_numpy())
    wd_rad = np.deg2rad(hourly["wind_direction_10m"].to_numpy())
    ws = hourly["wind_speed_10m"].to_numpy()
    hourly["u10_ms"] = -ws * np.sin(wd_rad)
    hourly["v10_ms"] = -ws * np.cos(wd_rad)

    grouped = hourly.groupby("date", as_index=False).agg(
        hours_count=("time", "count"),
        temp_mean_c=("temperature_2m", "mean"),
        temp_min_c=("temperature_2m", "min"),
        temp_max_c=("temperature_2m", "max"),
        dewpoint_mean_c=("dew_point_2m", "mean"),
        rh_mean_pct=("relative_humidity_2m", "mean"),
        rh_max_pct=("relative_humidity_2m", "max"),
        rh_magnus_mean_pct=("rh_magnus_pct", "mean"),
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

    grouped["wind_speed_mean_kmh"] = grouped["wind_speed_mean_ms"] * 3.6
    grouped["wind_speed_vec_ms"] = np.sqrt(grouped["u10_mean_ms"] ** 2 + grouped["v10_mean_ms"] ** 2)
    grouped["wind_dir_vec_deg"] = (np.rad2deg(np.arctan2(-grouped["u10_mean_ms"], -grouped["v10_mean_ms"])) + 360.0) % 360.0

    grouped.insert(0, "location_id", city_row["location_id"])
    grouped.insert(1, "city", city_row["city_display"])
    grouped["requested_latitude"] = float(city_row["latitude"])
    grouped["requested_longitude"] = float(city_row["longitude"])
    grouped["era5_grid_latitude"] = grid_lat
    grouped["era5_grid_longitude"] = grid_lon
    grouped["elevation_m"] = elevation_m
    grouped["era5_grid_cell_id"] = f"{grid_lat:.4f}_{grid_lon:.4f}"
    return grouped


def main():
    ref = pd.read_csv(CITY_REF)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)

    daily_frames = []
    city_summaries = []

    for idx, row in ref.iterrows():
        city_name = row["city_display"]
        slug = slugify(city_name)
        print(f"[{idx+1}/{len(ref)}] Fetching ERA5 hourly for {city_name} ({row['latitude']:.3f}, {row['longitude']:.3f})...", flush=True)
        payloads = []
        for c_start, c_end in DATE_CHUNKS:
            cpath = RAW_DIR / f"{slug}_era5_{c_start}_{c_end}.json.gz"
            was_cached = cpath.exists()
            payload = fetch_chunk(float(row["latitude"]), float(row["longitude"]), c_start, c_end, cpath)
            payloads.append(payload)
            if not was_cached:
                time.sleep(0.35)

        daily = aggregate_city_hourly_to_daily(row, payloads)
        daily_frames.append(daily)

        rh_diff = float(np.abs(daily["rh_mean_pct"] - daily["rh_magnus_mean_pct"]).mean())
        city_summaries.append(
            {
                "city": city_name,
                "daily_rows": int(len(daily)),
                "complete_24h_days": int((daily["hours_count"] == 24).sum()),
                "era5_grid_lat": float(daily["era5_grid_latitude"].iloc[0]),
                "era5_grid_lon": float(daily["era5_grid_longitude"].iloc[0]),
                "era5_grid_cell_id": str(daily["era5_grid_cell_id"].iloc[0]),
                "elevation_m": float(daily["elevation_m"].iloc[0]),
                "missing_temp_days": int(daily["temp_mean_c"].isna().sum()),
                "missing_pressure_msl_days": int(daily["pressure_msl_mean_hpa"].isna().sum()),
                "mean_rh_vs_magnus_diff_pct": round(rh_diff, 3),
            }
        )

    all_daily = pd.concat(daily_frames, ignore_index=True)
    all_daily = all_daily.sort_values(["city", "date"]).reset_index(drop=True)
    all_daily.to_csv(OUT_DAILY, index=False, compression="gzip")

    summary_df = pd.DataFrame(city_summaries)
    audit = {
        "phase": "Phase 3: ERA5 Historical Weather Acquisition",
        "source": "Copernicus ERA5 0.25-deg single-levels via Open-Meteo Historical Weather API (models=era5)",
        "timezone": "Asia/Karachi",
        "start_date": START_DATE,
        "end_date": END_DATE,
        "total_city_day_rows": int(len(all_daily)),
        "cities_count": int(all_daily["city"].nunique()),
        "unique_returned_era5_cells": int(all_daily["era5_grid_cell_id"].nunique()),
        "complete_24h_rows": int((all_daily["hours_count"] == 24).sum()),
        "max_abs_rh_vs_magnus_diff_pct": round(float(np.abs(all_daily["rh_mean_pct"] - all_daily["rh_magnus_mean_pct"]).max()), 3),
        "variables": HOURLY_VARS,
        "shared_grid_warning": (
            f"{all_daily['city'].nunique()} cities map onto {all_daily['era5_grid_cell_id'].nunique()} distinct ERA5 0.25-deg cells; "
            "cities in the same grid cell share identical coarse weather predictors."
        ),
        "operational_caveat": "ERA5 reanalysis arrives with a ~5-day lag; using realized ERA5 weather for target days represents a retrospective experiment.",
        "city_audit": city_summaries,
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"\nSaved {len(all_daily):,} daily ERA5 rows to {OUT_DAILY}")
    print(f"Unique returned ERA5 grid cells: {audit['unique_returned_era5_cells']} / {audit['cities_count']} cities")


if __name__ == "__main__":
    main()
