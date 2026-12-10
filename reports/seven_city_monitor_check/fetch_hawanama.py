"""Cache public Hawanama station reports; no model inputs are sent to the API."""

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
import gzip
from hashlib import sha256
import json
from math import asin, cos, radians, sin, sqrt
from pathlib import Path
import re
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen
import csv

PACKAGE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RAW = PACKAGE / "data/raw/paqi_hawanama_2026"
API = "https://hawanama-152782825429.asia-south1.run.app/api/v1"
START = date(2026, 1, 1)
END = date(2026, 8, 31)  # exclusive calendar-date bound
RADIUS_KM = 15
PROVIDER = "airvisual-paqi"


def study_cities():
    with (PACKAGE / "data/processed/punjab_cities_reference.csv").open() as f:
        return sorted(csv.DictReader(f), key=lambda r: -float(r["population"]))[:7]


def distance_km(lat, lon, s_lat, s_lon):
    a, b, c, d = map(radians, (float(lat), float(lon), float(s_lat), float(s_lon)))
    return 6371.0088 * 2 * asin(sqrt(sin((c-a)/2)**2 + cos(a)*cos(c)*sin((d-b)/2)**2))


def load_report(name):
    with gzip.open(RAW / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)["source_response"]


def download(name, route, params=None, *, destination=RAW):
    url = API + route + ("?" + urlencode(params) if params else "")
    path = destination / f"{name}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            saved = json.load(f)
        if saved["source_url"] != url:
            raise RuntimeError(f"Cached URL does not match {name}; use a separate snapshot.")
        return saved["source_response"]
    for attempt in range(4):
        try:
            with urlopen(Request(url, headers={"User-Agent": "Punjab-PM25-academic-verification/1.0"}),
                         timeout=75) as reply:
                raw = reply.read()
            payload = json.loads(raw)
            break
        except (HTTPError, URLError, TimeoutError) as e:
            if attempt == 3 or (isinstance(e, HTTPError) and e.code not in (429, 500, 502, 503, 504)):
                raise
            retry_after = e.headers.get("Retry-After", "") if isinstance(e, HTTPError) else ""
            sleep(int(retry_after) if retry_after.isdigit() else 3 * (attempt + 1))
    record = {"source_url": url, "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_body_sha256": sha256(raw).hexdigest(), "source_response": payload}
    path.write_bytes(gzip.compress(json.dumps(record, ensure_ascii=False, separators=(",", ":")).encode(),
                                   mtime=0))
    sleep(.3)
    return payload


def roster():
    coordinates = {r["location_id"]: r for r in load_report("openaq_locations")["results"]}
    selected = []
    for rank, row in enumerate(study_cities(), 1):
        city = row["city"]
        data = load_report(f"catalog_{city.lower()}")
        assert data["city"] == city and data["province"] == "Punjab" and data["country"] == "Pakistan"
        for r in data["stations"]:
            sid = r["station_id"]
            g = coordinates.get(sid)
            if (r["provider"] != PROVIDER or g is None or g["city"] != city or g["country"] != "PK"
                    or g["lat"] is None or g["lon"] is None
                    or re.search(r"\btest\b", r["station_name"], flags=re.I)):
                continue
            km = distance_km(row["latitude"], row["longitude"], g["lat"], g["lon"])
            if km <= RADIUS_KM:
                selected.append({"population_rank": rank, "city": city, "station_id": sid,
                                 "station_name": r["station_name"], "provider": PROVIDER,
                                 "hardware": g["hardware"], "latitude": g["lat"], "longitude": g["lon"],
                                 "distance_km": round(km, 5)})
    assert len({s["station_id"] for s in selected}) == len(selected)
    return sorted(selected, key=lambda s: (s["population_rank"], s["station_id"]))


def requests_for(stations):
    batch_size = 20
    for first in range(0, len(stations), batch_size):
        ids = [s["station_id"] for s in stations[first:first+batch_size]]
        day = START
        while day < END:
            stop = min(day + timedelta(days=28), END)
            # Timestamp labels refer to the hour ending then: hour 00 belongs to prior day.
            yield f"hourly_{day.isoformat()}_{first//batch_size+1:02d}", ids, day, stop
            day = stop


def validate_report(data, ids, day, stop):
    meta = data["meta"]
    assert meta["units"]["pm25"] == "µg/m³" and meta["tz"] == "Asia/Karachi"
    assert meta["start_pk"] == f"{day}T01:00:00+05:00"
    assert meta["end_pk"] == f"{stop}T01:00:00+05:00"
    assert "hour that ended" in meta["aggregation"]
    assert not meta["truncated"] and meta["row_count"] == len(data["rows"])
    assert set(ids) == {r["station_id"] for r in meta["stations"]}
    assert {r["provider"] for r in meta["stations"]} == {PROVIDER}


def fetch_hourly(job):
    name, ids, day, stop = job
    response = download(name, "/reports/stations/history", {
        "station_ids": ",".join(ids), "start": f"{day}T01:00:00+05:00",
        "end": f"{stop}T01:00:00+05:00", "parameters": "pm25", "include_punjab": "false",
    })
    validate_report(response, ids, day, stop)
    print(f"{name}: {len(response['rows']):,} hourly records", flush=True)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    download("openaq_locations", "/openaq/locations")
    for row in study_cities():
        city = row["city"]
        download(f"catalog_{city.lower()}", f"/reports/cities/{quote(city)}/stations", {
            "province": "Punjab", "country": "Pakistan", "include_punjab": "true", "include_test": "false",
        })
    stations = roster()
    print(f"{len(stations)} eligible stations by location/provider, before hourly checks.", flush=True)
    with ThreadPoolExecutor(max_workers=2) as workers:
        list(workers.map(fetch_hourly, requests_for(stations)))


if __name__ == "__main__":
    main()
