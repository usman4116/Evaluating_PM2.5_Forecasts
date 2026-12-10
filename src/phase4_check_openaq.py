"""Phase 4: Inspect independent OpenAQ ground-monitoring observations in Punjab.

1. Probes OpenAQ API v3 (checks if OPENAQ_API_KEY is available; transparently records
   HTTP 401 requirement if not set rather than fabricating broad coverage).
2. Lists and downloads public anonymous historical measurements from OpenAQ's AWS S3
   archive (`openaq-data-archive`) for US Diplomatic Post: Lahore (`locationid=8664`),
   the verified long-term reference-grade stationary monitor in Punjab.
3. Filters units/invalid values, aggregates hourly measurements into Asia/Karachi civil
   daily means requiring >= 18 valid hours (>=75% daily completeness), and compares
   reference-grade Lahore OpenAQ observations against World Bank modeled Lahore PM2.5.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import gzip
import io
import json
import os
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import http_client as requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WB_PM25_PATH = PROJECT_ROOT / "data" / "processed" / "punjab_pm25_daily.csv.gz"
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "openaq"
OUT_DAILY = PROJECT_ROOT / "data" / "processed" / "lahore_openaq_daily.csv.gz"
OUT_VALIDATION = PROJECT_ROOT / "data" / "processed" / "lahore_wb_vs_openaq.csv"
AUDIT_JSON = PROJECT_ROOT / "reports" / "phase4_openaq_audit.json"

S3_BASE = "https://openaq-data-archive.s3.amazonaws.com"
LAHORE_LOCATION_ID = 8664


def check_openaq_v3_api(city_ref: pd.DataFrame) -> dict:
    api_key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not api_key:
        resp = requests.get("https://api.openaq.org/v3/locations?iso=PK&limit=5", timeout=15)
        return {
            "api_v3_status": "api_key_required_not_configured",
            "http_status": int(resp.status_code),
            "message": resp.text[:200],
            "punjab_cities_discovered_via_api": 0,
        }

    headers = {"X-API-Key": api_key}
    # bounding box for Punjab 27.5..34.5N, 69.5..75.5E -> bbox=minX,minY,maxX,maxY
    resp = requests.get(
        "https://api.openaq.org/v3/locations",
        params={"bbox": "69.5,27.5,75.5,34.5", "limit": 200},
        headers=headers,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    results = data.get("results", [])
    return {
        "api_v3_status": "authenticated",
        "http_status": int(resp.status_code),
        "punjab_locations_returned": len(results),
        "sample_names": [r.get("name") for r in results[:20]],
    }


def list_s3_keys(location_id: int) -> list[str]:
    keys = []
    token = None
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    prefix = f"records/csv.gz/locationid={location_id}/"
    while True:
        params = {"list-type": "2", "prefix": prefix, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = requests.get(S3_BASE, params=params, timeout=30)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        for c in root.findall("s3:Contents", ns):
            k = c.find("s3:Key", ns).text
            if k.endswith(".csv.gz"):
                keys.append(k)
        trunc = root.find("s3:IsTruncated", ns)
        if trunc is not None and trunc.text == "true":
            token = root.find("s3:NextContinuationToken", ns).text
        else:
            break
    return sorted(keys)


def download_and_parse_s3_key(key: str) -> pd.DataFrame:
    local_file = RAW_DIR / key
    if local_file.exists():
        content = local_file.read_bytes()
    else:
        url = f"{S3_BASE}/{key}"
        r = requests.get(url, timeout=30)
        r.raise_for_status()
        content = r.content
        local_file.parent.mkdir(parents=True, exist_ok=True)
        local_file.write_bytes(content)

    with gzip.open(io.BytesIO(content), "rt", encoding="utf-8") as f:
        df = pd.read_csv(f)
    return df


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DAILY.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_JSON.parent.mkdir(parents=True, exist_ok=True)

    api_status = check_openaq_v3_api(pd.DataFrame())
    print(f"OpenAQ API v3 check: {api_status['api_v3_status']} (HTTP {api_status['http_status']})")

    print(f"Listing OpenAQ S3 archive keys for US Diplomatic Post: Lahore (locationid={LAHORE_LOCATION_ID})...")
    keys = list_s3_keys(LAHORE_LOCATION_ID)
    print(f"Found {len(keys)} daily compressed files in S3 archive.")

    frames = []
    failed = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futures = {pool.submit(download_and_parse_s3_key, k): k for k in keys}
        for i, fut in enumerate(as_completed(futures), start=1):
            try:
                frames.append(fut.result())
            except Exception:
                failed += 1
            if i % 500 == 0 or i == len(keys):
                print(f"  Processed {i}/{len(keys)} OpenAQ files...", flush=True)

    raw_df = pd.concat(frames, ignore_index=True)
    pm = raw_df[raw_df["parameter"] == "pm25"].copy()
    pm["value"] = pd.to_numeric(pm["value"], errors="coerce")
    pm["dt"] = pd.to_datetime(pm["datetime"], utc=True, errors="coerce")
    pm = pm.dropna(subset=["dt", "value"]).copy()

    # Screen negative / sensor fault codes (OpenAQ StateAir uses -999 for missing)
    negative_count = int((pm["value"] < 0).sum())
    extreme_count = int((pm["value"] > 2000).sum())
    pm_clean = pm[(pm["value"] >= 0) & (pm["value"] <= 2000)].copy()

    pm_clean["dt_local"] = pm_clean["dt"].dt.tz_convert("Asia/Karachi")
    pm_clean["date"] = pm_clean["dt_local"].dt.strftime("%Y-%m-%d")

    daily = pm_clean.groupby("date", as_index=False).agg(
        location_id=("location_id", "first"),
        location_name=("location", "first"),
        latitude=("lat", "first"),
        longitude=("lon", "first"),
        units=("units", "first"),
        valid_hours=("value", "count"),
        openaq_pm25_mean=("value", "mean"),
        openaq_pm25_median=("value", "median"),
        openaq_pm25_max=("value", "max"),
    )
    daily["meets_75pct_completeness"] = daily["valid_hours"] >= 18
    daily = daily.sort_values("date").reset_index(drop=True)
    daily.to_csv(OUT_DAILY, index=False, compression="gzip")

    # Compare against World Bank Modeled Lahore PM2.5 on complete (>=18h) days
    wb = pd.read_csv(WB_PM25_PATH)
    wb_lhr = wb[wb["city"] == "Lahore"][["date", "pm25"]].rename(columns={"pm25": "wb_modeled_pm25"})
    comp = daily[daily["meets_75pct_completeness"]].merge(wb_lhr, on="date", how="inner").copy()
    comp["diff_wb_minus_openaq"] = comp["wb_modeled_pm25"] - comp["openaq_pm25_mean"]
    comp["abs_diff"] = comp["diff_wb_minus_openaq"].abs()
    comp.to_csv(OUT_VALIDATION, index=False)

    y_obs = comp["openaq_pm25_mean"].to_numpy()
    y_wb = comp["wb_modeled_pm25"].to_numpy()
    pearson_r = float(np.corrcoef(y_obs, y_wb)[0, 1]) if len(comp) > 1 else np.nan
    mae_wb_vs_obs = float(np.mean(np.abs(y_obs - y_wb))) if len(comp) > 0 else np.nan
    rmse_wb_vs_obs = float(np.sqrt(np.mean((y_obs - y_wb) ** 2))) if len(comp) > 0 else np.nan
    bias_wb_minus_obs = float(np.mean(y_wb - y_obs)) if len(comp) > 0 else np.nan

    # Yearly breakdown
    comp["year"] = comp["date"].str.slice(0, 4)
    yearly = []
    for yr, grp in comp.groupby("year"):
        yearly.append(
            {
                "year": yr,
                "overlapping_complete_days": int(len(grp)),
                "openaq_mean_ug_m3": round(float(grp["openaq_pm25_mean"].mean()), 2),
                "wb_modeled_mean_ug_m3": round(float(grp["wb_modeled_pm25"].mean()), 2),
                "pearson_r": round(float(np.corrcoef(grp["openaq_pm25_mean"], grp["wb_modeled_pm25"])[0, 1]), 3)
                if len(grp) > 2
                else None,
                "mae_wb_vs_openaq": round(float(np.mean(np.abs(grp["openaq_pm25_mean"] - grp["wb_modeled_pm25"]))), 2),
            }
        )

    audit = {
        "phase": "Phase 4: Independent Ground Monitor Check (OpenAQ)",
        "api_v3_discovery": api_status,
        "s3_reference_station": {
            "location_id": LAHORE_LOCATION_ID,
            "station_name": "US Diplomatic Post: Lahore (StateAir Lahore)",
            "latitude": float(daily["latitude"].iloc[0]),
            "longitude": float(daily["longitude"].iloc[0]),
            "parameter": "pm25",
            "units": str(daily["units"].iloc[0]),
            "s3_files_found": len(keys),
            "s3_files_failed": failed,
            "hourly_rows_total": int(len(pm)),
            "hourly_negative_or_sentinel_filtered": negative_count,
            "hourly_above_2000_filtered": extreme_count,
            "daily_rows_total": int(len(daily)),
            "daily_rows_ge_18h_valid": int(daily["meets_75pct_completeness"].sum()),
            "date_min": str(daily["date"].min()),
            "date_max": str(daily["date"].max()),
        },
        "coverage_limitation_disclosure": (
            "Without an OpenAQ API v3 X-API-Key, automated multi-city API discovery across all 20 Punjab cities returned HTTP 401. "
            "Public S3 archival extraction verified long-term reference-grade ground monitoring in Lahore (locationid=8664, 2019-2025). "
            "Independent ground truth for the remaining 19 Punjab cities is not yet present in this local extract and must be explicitly disclosed."
        ),
        "wb_modeled_vs_openaq_lahore": {
            "overlapping_complete_days": int(len(comp)),
            "openaq_mean_ug_m3": round(float(y_obs.mean()), 2),
            "wb_modeled_mean_ug_m3": round(float(y_wb.mean()), 2),
            "pearson_r": round(pearson_r, 4),
            "mae_ug_m3": round(mae_wb_vs_obs, 2),
            "rmse_ug_m3": round(rmse_wb_vs_obs, 2),
            "bias_wb_minus_openaq": round(bias_wb_minus_obs, 2),
            "yearly_comparison": yearly,
        },
    }
    AUDIT_JSON.write_text(json.dumps(audit, indent=2) + "\n")
    print(f"Lahore OpenAQ complete days (>=18h): {audit['s3_reference_station']['daily_rows_ge_18h_valid']} ({audit['s3_reference_station']['date_min']}..{audit['s3_reference_station']['date_max']})")
    print(f"WB Modeled vs OpenAQ Measured (N={len(comp)}): r={pearson_r:.3f}, MAE={mae_wb_vs_obs:.2f}, Mean Bias={bias_wb_minus_obs:+.2f} ug/m3")


if __name__ == "__main__":
    main()
