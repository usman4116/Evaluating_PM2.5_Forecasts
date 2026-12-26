# Punjab PM₂.₅ | Final paper and research files

**Main finding:** The same next-day forecasts matched the World Bank pollution category on 71.1% of the seven-city cases, but matched the measured category on only 38.6%. In a separate smog-season test, a station-trained model improved three-day error over simply reusing the last reading. Neither experiment validates a live warning service.

## Journal manuscript

| File | Contents |
|---|---|
| [Manuscript](journal/Punjab_PM25_Manuscript.pdf) | Journal version with additional analyses and four figures |
| [Editable LaTeX](journal/Punjab_PM25_LaTeX.zip) | Matching source, figures and references |
| [Replication supplement](journal/Punjab_PM25_Replication.zip) | Scripts, scores, model comparisons and verification record |

The original feature matrix reproduced all 144 benchmark rows at the recorded precision. A full weather rebuild retained the 32.5 percentage-point next-day agreement gap and detected 11 of 124 severe measured city-days, compared with 12 for the frozen forecasts. The supplement also tests transfer from Lahore and evaluates the station models from March through August 2026.

For replication, use the [original study snapshot](https://github.com/usman4116/Evaluating_PM2.5_Forecasts/tree/9c4a37b6208471080228a5d6cda8f191de8078f7) with the supplement. The earlier conference-style paper and its build scripts remain available below.

## Original research package

| Item | What it contains |
|---|---|
| [Research paper (PDF)](output/pdf/punjab_pm25_final.pdf) | Two-column IEEE conference–style manuscript in black-and-white format with two research questions, detailed methods, evidence tables, and limitations. |
| [Editable paper (ZIP)](paper/punjab_pm25_editable_source.zip) · [Unpacked LaTeX](paper/latex/main.tex) | Matching LaTeX source, figures, bibliography, and required template files. |
| [Streamlit dashboard](dashboard/app.py) | Explore the saved ground-monitor comparisons, errors, severe cases, and station coverage. |
| [Raw data](data/raw/) · [Processed data](data/processed/) | Archived World Bank estimates, weather, ground-monitor readings, analysis data, and saved predictions. |
| [Forecasting code](src/) · [Fitted models](models/) | Original 20-city modeling pipeline, saved city ensembles, and fitted station-season models. |
| [Analysis and reproduction](reports/TECHNICAL_NOTES.md) | Evidence, provenance, and commands to reproduce the benchmark, ground comparisons, manuscript tables, and figures. |
| [Before submitting](SUBMISSION_CHECKLIST.md) | Author details and journal requirements still to confirm. The manuscript has not been submitted. |

## Open the dashboard

On this project’s Linux setup, open a terminal in the `finalpaper` folder and run:

```bash
bash run_dashboard.sh
```

Then open [http://127.0.0.1:8501](http://127.0.0.1:8501). Stop the dashboard with **Ctrl+C** in the terminal. If that port is already in use, run `bash run_dashboard.sh --server.port=8510` and open port `8510` instead.

On another machine, install the dashboard libraries and start Streamlit from the folder:

```bash
python -m pip install -r dashboard/requirements.txt
python -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

Keep the folders together. The dashboard reads the saved results locally, without calling an air-quality service or retraining a model. Choose **Seven-city audit** for the original forecasts or **Station model** for the held-out smog season. City, station, and forecast-lead filters show how much data each score is based on. A city with no eligible test records shows no score, not zero accuracy.

The dashboard has its own lightweight [dependency list](dashboard/requirements.txt). The [full research dependencies](requirements.txt) are only needed to rerun the analyses. Python packages and older manuscript drafts are not bundled.
