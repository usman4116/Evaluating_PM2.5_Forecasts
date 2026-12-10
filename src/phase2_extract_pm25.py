"""Phase 2: Extract daily PM2.5 dataset for the 20 Punjab cities directly from raw archive.

Reads PM25_Middle_East_North_Africa_Afghanistan_Pakistan.zip in Python chunks
(bypassing Excel limits), filters strictly by verified GeoNames IDs for Punjab
(PAK006), performs rigorous integrity checks without fabricating missing dates,
and saves the clean daily target table.
"""
from pathlib import Path
import json
import zipfile
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_ZIP = PROJECT_ROOT / "data" / "raw" / "wb_pm25" / "PM25_Middle_East_North_Africa_Afghanistan_Pakistan.zip"
CITY_REF = PROJECT_ROOT / "data" / "processed" / "punjab_cities_reference.csv"


def main():
    ref = pd.read_csv(CITY_REF)
    target_gids = set(ref["geonameid"].astype(int).tolist())
    gid_to_meta = ref.set_index("geonameid")[["location_id", "city_display", "subregion"]].to_dict("index")

    chunks = []
    total_raw_rows = 0
    with zipfile.ZipFile(RAW_ZIP) as zf:
        inner_name = zf.namelist()[0]
        with zf.open(inner_name) as f:
            for chunk in pd.read_csv(f, chunksize=250_000):
                total_raw_rows += len(chunk)
                sub = chunk[
                    (chunk["adm0_wb_a3"] == "PAK")
                    & (chunk["adm1cd_c"] == "PAK006")
                    & (chunk["geonameid"].isin(target_gids))
                ].copy()
                if len(sub) > 0:
                    chunks.append(sub)

    df = pd.concat(chunks, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df["pm25"] = pd.to_numeric(df["pm25"], errors="coerce")

    # Attach canonical city display and location_id
    df["location_id"] = df["geonameid"].map(lambda g: gid_to_meta[int(g)]["location_id"])
    df["city"] = df["geonameid"].map(lambda g: gid_to_meta[int(g)]["city_display"])
    df["subregion"] = df["geonameid"].map(lambda g: gid_to_meta[int(g)]["subregion"])

    # Quality & duplicate checks
    dup_count = int(df.duplicated(subset=["location_id", "date"]).sum())
    neg_count = int((df["pm25"] < 0).sum())
    nan_count = int(df["pm25"].isna().sum())
    inf_count = int((~np.isfinite(df["pm25"].dropna())).sum())

    assert dup_count == 0, f"Duplicate city-date rows found: {dup_count}"
    assert neg_count == 0, f"Negative PM2.5 values found: {neg_count}"
    assert nan_count == 0, f"NaN PM2.5 values found: {nan_count}"
    assert inf_count == 0, f"Non-finite PM2.5 values found: {inf_count}"

    df = df.sort_values(["city", "date"]).reset_index(drop=True)
    keep_cols = [
        "location_id",
        "geonameid",
        "city",
        "subregion",
        "date",
        "latitude",
        "longitude",
        "population",
        "pm25",
    ]
    out_df = df[keep_cols]

    out_path = PROJECT_ROOT / "data" / "processed" / "punjab_pm25_daily.csv.gz"
    out_df.to_csv(out_path, index=False, compression="gzip")

    # Summary stats per city
    per_city = (
        out_df.groupby("city")["pm25"]
        .agg(["count", "mean", "median", "min", "max", "std"])
        .round(2)
        .reset_index()
        .to_dict("records")
    )

    audit = {
        "phase": "Phase 2: World Bank PM2.5 Extraction",
        "source_zip": str(RAW_ZIP),
        "raw_archive_rows_scanned": int(total_raw_rows),
        "extracted_punjab_rows": int(len(out_df)),
        "cities_count": int(out_df["city"].nunique()),
        "date_min": str(out_df["date"].min()),
        "date_max": str(out_df["date"].max()),
        "quality_checks": {
            "duplicate_city_date_keys": dup_count,
            "negative_values": neg_count,
            "missing_nan_values": nan_count,
            "non_finite_values": inf_count,
            "imputation_applied": False,
        },
        "global_pm25_stats": {
            "mean": round(float(out_df["pm25"].mean()), 2),
            "median": round(float(out_df["pm25"].median()), 2),
            "min": round(float(out_df["pm25"].min()), 2),
            "max": round(float(out_df["pm25"].max()), 2),
            "p95": round(float(out_df["pm25"].quantile(0.95)), 2),
        },
        "per_city_summary": per_city,
    }
    audit_path = PROJECT_ROOT / "reports" / "phase2_pm25_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")

    print(f"Scanned {total_raw_rows:,} raw rows -> Extracted {len(out_df):,} clean Punjab PM2.5 rows.")
    print(f"Range: {audit['date_min']} to {audit['date_max']} | Mean PM2.5: {audit['global_pm25_stats']['mean']} ug/m3")


if __name__ == "__main__":
    main()
