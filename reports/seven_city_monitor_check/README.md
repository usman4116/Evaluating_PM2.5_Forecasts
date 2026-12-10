# Seven-city ground-monitor check

This is an independent **scoring step** on the saved 2026 forecasts: no station observations were explicitly used to fit or tune the ensemble. The World Bank product used by the model may itself incorporate monitor data, so independence from the upstream product is not established.

## What the test found

| City | Stations with ≥1 eligible day in the archive | Next-day dates matched (out of 221) | Next-day mean absolute error, µg/m³ |
|---|---:|---:|---:|
| Lahore | 37 | 221 | 31.24 |
| Faisalabad | 1 | 75 | 33.23 |
| Rawalpindi | 7 | 221 | 22.12 |
| Gujranwala | 2 | 185 | 36.44 |
| Multan | 4 | 216 | 19.29 |
| Sargodha | 2 | 107 | 34.83 |
| Sialkot | 4 | 211 | 30.86 |
| **Pooled** | **57** | **1,236 / 1,547** | **28.67** |

- Next-day pollution-category agreement was **38.6% against the monitors**, versus **71.1% against the World Bank product on the exact same city-days**. The earlier **65.6%** was against the World Bank product on the full 20-city next-day test.
- On 1,187 next-day pairs where the same stations had sufficient coverage on both dates, the model's average absolute error was **29.14 µg/m³**. Simply reusing the previous day's station average on the same pairs gave **16.37 µg/m³**. That baseline had lower pooled mean absolute error at all three leads and in all seven cities at one day.
- The ensemble caught **12 of the 124 measured severe city-days** at one day and produced five false alarms, using the U.S. EPA concentration threshold of 125.5 µg/m³ for the Very Unhealthy-or-worse diagnostic. This is not Pakistan's official AQI or performance of a live warning service.
- Coverage was uneven. Faisalabad's 75 next-day matches came from one site (Feb. 22–June 11); Sargodha's 107 matches began on Feb. 22. This is neither a representative sample across each city nor a full smog-season test.

## Source and selection

**Attribution:** Pakistan Air Quality Initiative (2026), [Hawanama: real-time air quality data for Pakistan and South Asia](https://hawanama-dashboard.web.app/about/), CC BY 4.0 as stated in the methodology. The downloaded public hourly station responses were cached without changing their measurement values. This analysis subset, daily means, matches, and scores are derived here; PAQI did not produce these forecast results. The service may revise historical readings; use this archived snapshot to reproduce the paper.

- [Station API schema](https://hawanama-152782825429.asia-south1.run.app/api/v1/openapi.json): `/reports/cities/{city}/stations` provides reporting metadata, `/openaq/locations` provides coordinates, `/reports/stations/history` returns hourly measured concentrations and QC states. Hawanama's gridded estimates and AQI are not observations in this evaluation.
- The cities are the top seven by population **among the 20 entries in the saved city table**, not a claim about the latest census. Eligible stations had exact city and province/country metadata, were within 15 km of the study coordinate, were cataloged as `airvisual-paqi`, and were not marked as test devices. This is a consistent community-sensor source, not the EPA reference network. Hardware is listed as unknown in the public locations feed. No government monitor data were pooled into the station means.
- Hour labels represent the **end** of the hour. Use local time (Asia/Karachi) and assign midnight to the day ending then. Keep nonnegative values through 2,000 µg/m³ and QC `OK` or `raw`. The returned data were all marked `raw`; the 40,582 excluded values were invalid or missing. This filter does not certify calibration. Identical repeated hours would be collapsed and conflicting repeats removed; neither occurred in the snapshot.
- Average at least 18 unique hourly concentrations per station-day (no filling). Average station-day means equally within city-day. Match by forecast **target date**, not the date from which the forecast was made. For the observed persistence comparison, require eligible readings at both dates from the same stations, then average the common stations at both ends and rescore the model on those same pairs. This is retrospective; station availability is known at both ends and past values are assumed available once that day is complete.
- The reported block intervals use 4,000 paired 14-day resamples across target dates, resampling all cities jointly and preserving unobserved dates in the calendar. These are estimates for this period and station network; they do not include uncertainty about siting, calibration, or upstream data. `results.json` also includes the 24-hour-only sensitivity check, both concentration and category scores, and month-by-month coverage.

## Reproduce

Run from the research package root using the project's Python environment (pandas, NumPy, PyArrow):

```bash
python reports/seven_city_monitor_check/verify.py
python reports/seven_city_monitor_check/test_verify.py
python reports/ieee_access_manuscript/make_figures.py
```

The first command needs no network or model retraining. Public request URLs, UTC retrieval timestamps, source-body SHA-256 digests, and the parsed JSON responses are preserved in [`data/raw/paqi_hawanama_2026/`](../../data/raw/paqi_hawanama_2026/). `fetch_hawanama.py` describes how that snapshot was produced and reuses it if present. Refetches can return revised values or a changed catalog.

| File | Role |
|---|---|
| `station_inventory.json` | Candidate station names, IDs, coordinates, provider, and eligible-day coverage, including zero-use stations. |
| `station_day_pm25.parquet` | Stations and local calendar days meeting the main completeness rule. |
| `matched_forecasts.parquet` | All frozen forecasts matched to measured target days, with World Bank target and reference values explicitly labeled. |
| `paired_persistence_forecasts.parquet` | Common-station comparison at the reference and target dates. |
| `results.json` | Per-city and pooled coverage, metrics, and sensitivity analysis at each lead. |
