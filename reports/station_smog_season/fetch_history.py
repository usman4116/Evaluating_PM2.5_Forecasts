"""Extend the archived PAQI hourly snapshot into 2024–25, without changing it."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seven_city_monitor_check"))
from fetch_hawanama import PACKAGE, download, roster, validate_report

RAW = PACKAGE / "data/raw/paqi_hawanama_2024_2025"
START = date(2024, 10, 1)
END = date(2026, 1, 1)


def history_jobs(stations):
    # Month windows match the provider's limits and make gaps auditable.
    month = START
    while month < END:
        stop = (month.replace(day=28) + timedelta(days=4)).replace(day=1)
        for i in range(0, len(stations), 25):
            ids = [s["station_id"] for s in stations[i:i+25]]
            yield f"hourly_{month}_{i // 25 + 1:02d}", ids, month, stop
        month = stop


def fetch(job):
    name, ids, day, stop = job
    data = download(name, "/reports/stations/history", {
        "station_ids": ",".join(ids), "start": f"{day}T01:00:00+05:00",
        "end": f"{stop}T01:00:00+05:00", "parameters": "pm25", "include_punjab": "false",
    }, destination=RAW)
    validate_report(data, ids, day, stop)
    print(f"{name}: {len(data['rows']):,}", flush=True)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(fetch, history_jobs(roster())))
