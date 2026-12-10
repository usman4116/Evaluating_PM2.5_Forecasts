# Station-trained smog-season follow-up

This is a **new benchmark**, not a replacement for the original seven-city test. The old model learned the World Bank modeled product. The new models learn changes in measured PM₂.₅ at individual community stations. They use earlier station readings and, in one variant, archived GFS weather forecasts. No World Bank pollution values are used by these station models.

## Results

Training labels end September 30, 2025. The test label window is October 1, 2025–February 28, 2026 (151 days). The past-day baseline below simply carries the reference-day reading forward. Lower mean absolute error (MAE) is better.

| Forecast lead | Test station-days | Station persistence MAE | Station-history LightGBM MAE | Station-history + GFS LightGBM MAE | 95% paired interval, GFS model minus persistence |
|---|---:|---:|---:|---:|---:|
| 1 day | 2,600 | 23.43 | 23.50 | 22.72 | −3.32 to +1.99 |
| 3 days | 2,561 | 37.17 | 37.44 | 30.74 | −11.56 to −2.71 |
| 7 days | 2,532 | 44.72 | 46.19 | 44.28 | −9.06 to +9.09 |

All errors and differences are in µg/m³. At three days the weather model's average error was **17.3% lower** than persistence; the next-day improvement is not clear given its uncertainty, and the seven-day model had higher RMSE than persistence. The next-day weather model correctly matched the measured category on **75.9%** of its test pairs, versus **74.0%** for station persistence. This cannot be compared directly with the old 38.6%: the models use different inputs, test dates, and definitions of what is being predicted (individual stations versus monitored-city averages).

**Coverage matters:** The pooled next-day test covered all 151 calendar dates, but **85.6%** of cases came from Lahore. Faisalabad had one next-day pair; Sargodha and Sialkot had no stations that met the earlier-training coverage rule. Rawalpindi, Gujranwala, and Multan had additional matches. Individual stations did not report on every day. The results describe one archived season at eligible community sensors, not regulatory monitors, all of Punjab, or a live warning service.

## Reproduce offline

From the package root, in the project's Python environment:

```bash
python reports/station_smog_season/fit_and_test.py
python reports/station_smog_season/test_station.py
```

- [`PROTOCOL.md`](PROTOCOL.md) states the screening, date split, model design and comparison rules.
- `screened_station_days.parquet` contains station-day means and valid-hour counts before the history screen.
- `station_coverage.json` records training eligibility and test pairs for each station.
- `test_predictions.parquet` contains all compared predictions, outcomes and both dates.
- `results.json` records all lead/city/month scores, paired intervals and input-quality counts.
- [`models/station_smog_season/`](../../models/station_smog_season/) contains the six fitted LightGBM boosters. They predict a *change* and require the reference-day value plus the input features documented in the code. They are research artifacts, not a live model endpoint.

**Data attribution:** Pakistan Air Quality Initiative (2026), [Hawanama](https://hawanama-dashboard.web.app/about/), CC BY 4.0. Original public API responses with their URLs and retrieval metadata are cached under [`data/raw/paqi_hawanama_2024_2025/`](../../data/raw/paqi_hawanama_2024_2025/) and [`data/raw/paqi_hawanama_2026/`](../../data/raw/paqi_hawanama_2026/). This project produced the screening, aggregation and modeling, not PAQI. `fetch_history.py` records how the additional 45 API responses were acquired; refetches may differ if the archive is revised. GFS inputs are from the packaged [Open-Meteo Previous Runs](https://open-meteo.com/en/docs/previous-runs-api) extraction.
