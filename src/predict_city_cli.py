"""Command-line multi-horizon Weather & PM2.5 forecast tool for Punjab cities."""
from datetime import datetime
from pathlib import Path
import argparse
import sys
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live_forecast import fetch_live_gfs_with_past14, predict_live_all_cities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--city", default=None, help="Filter output to a single Punjab city (e.g., Lahore)")
    parser.add_argument("--recent-pm25", type=float, default=None, help="Optional current daily PM2.5 (ug/m3) override for --city")
    parser.add_argument("--json", action="store_true", help="Print JSON output")
    args = parser.parse_args()

    panel = fetch_live_gfs_with_past14()
    avail_dates = sorted(panel["date"].unique())
    today = pd.Timestamp.now(tz="Asia/Karachi").strftime("%Y-%m-%d")
    issue_date = today if today in set(avail_dates) else avail_dates[14]

    custom = None
    if args.recent_pm25 is not None:
        if not args.city:
            raise ValueError("--recent-pm25 requires --city")
        custom = {args.city: [args.recent_pm25] * 7}

    preds = predict_live_all_cities(panel, custom_recent_pm25_by_city=custom, issue_date_str=issue_date)
    if args.city:
        preds = preds[preds["city"].str.lower() == args.city.lower()].copy()
        if len(preds) == 0:
            raise ValueError(f"City '{args.city}' not found in the 20-city Punjab network.")

    if args.json:
        print(preds.to_json(orient="records", indent=2))
    else:
        cols = [
            "city",
            "horizon_days",
            "target_date",
            "pred_pm25_ug_m3",
            "ci80_low",
            "ci80_high",
            "aqi",
            "aqi_category",
            "gfs_temp_c",
            "gfs_rh_pct",
            "gfs_rain_mm",
            "gfs_wind_kmh",
            "gfs_pressure_hpa",
        ]
        print(f"Issue Date: {issue_date} | Live NOAA GFS + Ensemble Multi-Horizon Forecast")
        print(preds[cols].to_string(index=False))


if __name__ == "__main__":
    main()
