# Technical notes and reproducibility

The manuscript distinguishes the 20-city modeled-product benchmark, the seven-city matched verification, and the separately fitted station-season test. These files make the comparisons inspectable.

## What the package reproduces

- [Seven-city audit](seven_city_monitor_check/README.md): reads the archived PAQI responses and saved World Bank-trained forecasts, builds complete-enough city means, matches on target date, and scores both verification sources and the common-station persistence comparison. It does not refit the original product ensemble; the package includes its [training code](../src/upgrade_accuracy_pipeline.py) and [fitted models](../models/v2/).
- [Station season](station_smog_season/README.md) and [analysis protocol](station_smog_season/PROTOCOL.md): rebuilds site-day data from the archived hours, fits both station variants at each lead, and reproduces the held-out forecasts. The six fitted boosters are in [`models/station_smog_season`](../models/station_smog_season/).
- [Reference comparison](manuscript_revision/matched_category_comparison.json): the modeled-minus-measured category agreement gap on matched cases, the counts of forecasts that matched one or both references, and 7-, 14-, and 21-day paired intervals.
- [Related work with DOI links](manuscript_revision/literature_review.md): detailed comparison of the ten published studies discussed in the manuscript. The [20-city numerical audit](manuscript_revision/audit_results.json) supplies the supporting product benchmark and retains exploratory checks not repeated in this article.

## Run the checks

Use the project’s Python environment, or install the libraries in the [research requirements](../requirements.txt). Versions used for the study are in [`ENVIRONMENT.txt`](../ENVIRONMENT.txt). Match those versions when loading fitted models.

From the `finalpaper` folder:

```bash
python reports/seven_city_monitor_check/verify.py
python reports/station_smog_season/fit_and_test.py
python reports/seven_city_monitor_check/test_verify.py
python reports/station_smog_season/test_station.py
python dashboard/test_dashboard.py
python paper/make_tables.py
python paper/make_figure.py
```

The first two commands regenerate their saved artifacts in place. They read the bundled public data snapshots and make no network requests. The dashboard tests verify scores against saved reference results for every lead and exercise the city and site filters, including sparse and missing records. The last two commands generate manuscript tables, the reference-gap diagnostic, and figures from the saved evidence without fitting a model. To compile, follow [the build instructions](../paper/latex/BUILD.md). Running `sha256sum -c SHA256SUMS.txt` from the `finalpaper` folder checks the delivered snapshot before regeneration.

## Replay the 20-city modeled-product benchmark

From `finalpaper`, run:

```bash
python reports/manuscript_revision/reproduce_audit.py --replay-bundles \
  --world-bank-zip data/raw/wb_pm25/PM25_Middle_East_North_Africa_Afghanistan_Pakistan.zip
```

The replay uses the included dataset and fitted city models, not new weather downloads or retraining, and rewrites the numerical audit and its supporting figures. Use `--replay-bundles` only with trusted model files. The [original pipeline](../src/) is included for reference; some original pipeline steps fetch data over the internet and are not needed to reproduce the manuscript from the snapshot.

## Source attribution

- **Ground readings:** Pakistan Air Quality Initiative (2026), [Hawanama](https://hawanama-dashboard.web.app/about/), CC BY 4.0 as documented by PAQI. The public hourly responses are kept unchanged inside their archive wrappers. Screening, local-day aggregation, matching, and scoring are this study’s work. This data source is not described as a reference-grade network.
- **Modeled product:** [World Bank daily city-level PM₂.₅ estimates](https://datacatalog.worldbank.org/search/dataset/0067162/daily-city-level-air-pollution-pm2-5-estimates-2018-2026); consult the source license. The frozen predictions include modeled target and reference values and identify them separately from measurements.
- **Weather:** [Open-Meteo Previous Runs archive](https://open-meteo.com/en/docs/previous-runs-api), Global Forecast System; the saved daily extraction retains the original target-date keys. See also the [historical weather documentation](https://open-meteo.com/en/docs/historical-weather-api) for ERA5 in the product-model experiment.
- **Category diagnostic:** [U.S. EPA, 2024 concentration breakpoints](https://nepis.epa.gov/Exe/ZyPURL.cgi?Dockey=P101AP0Q.txt). These bands are used consistently across both tests and are not Pakistan’s official air quality index.
