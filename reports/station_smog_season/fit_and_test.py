"""Retrospective station-trained benchmark with a blocked smog-season holdout."""

import gzip
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from fetch_history import HERE, PACKAGE, RAW, START, history_jobs, roster, validate_report
from fetch_hawanama import load_report, requests_for
from verify import CITIES, DATE, OBS, T, metrics

TEST_START = pd.Timestamp("2025-10-01")
TEST_END_EXCL = pd.Timestamp("2026-03-01")
MIN_TRAIN_DAYS = 60
HORIZONS = (1, 3, 7)
PERS = "station_persistence"
CLIM = "station_month_median"
HISTORY = "station_history_lgbm"
WEATHER = "station_gfs_lgbm"
MODELS = (CLIM, PERS, HISTORY, WEATHER)
LAG_COLS = ["pm_t", "lag_1d", "lag_2d", "lag_3d", "lag_7d", "lag_14d",
            "mean_3d", "mean_7d", "mean_14d", "n_3d", "n_7d", "n_14d", "delta_1d"]
CONTEXT_COLS = ["latitude", "longitude", "season_sin", "season_cos", "weekday_sin", "weekday_cos"]
HISTORY_COLS = LAG_COLS + CONTEXT_COLS
SETTINGS = {"objective": "regression_l1", "n_estimators": 350, "learning_rate": .035,
            "num_leaves": 15, "min_child_samples": 40, "reg_lambda": 10,
            "verbosity": -1, "random_state": 2026, "n_jobs": 2, "deterministic": True, "force_col_wise": True}


def load_hourly(stations):
    frames = []

    def add_response(response, ids, start, stop):
        validate_report(response, ids, start, stop)
        if not response["rows"]:
            return
        f = pd.DataFrame(response["rows"])
        f["end_utc"] = pd.to_datetime(f["timestamp_utc"], utc=True)
        assert f["end_utc"].eq(pd.to_datetime(f["timestamp_pk"], utc=True)).all()
        lower = pd.Timestamp(f"{start}T01:00:00", tz=T)
        upper = pd.Timestamp(f"{stop}T01:00:00", tz=T)
        assert f["end_utc"].between(lower, upper, inclusive="left").all()
        assert f["station_id"].isin(ids).all()
        frames.append(f[["station_id", "end_utc", "qc_state", "pm25"]])

    for name, ids, start, stop in history_jobs(stations):
        with gzip.open(RAW / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
            add_response(json.load(handle)["source_response"], ids, start, stop)
    for name, ids, start, stop in requests_for(stations):
        if pd.Timestamp(start) >= TEST_END_EXCL:
            continue
        add_response(load_report(name), ids, start, stop)
    f = pd.concat(frames, ignore_index=True)
    end_pk = f.end_utc.dt.tz_convert(T)
    return f.loc[end_pk.lt(TEST_END_EXCL.tz_localize(T) + pd.Timedelta(hours=1))].copy()


def clean_daily(f):
    value = pd.to_numeric(f.pm25, errors="coerce")
    valid = f.qc_state.isin(["OK", "raw"]) & f.end_utc.eq(f.end_utc.dt.floor("h")) & value.between(0, 2000)
    hourly = f.loc[valid, ["station_id", "end_utc"]].assign(pm25=value.loc[valid])
    unique = hourly.groupby(["station_id", "end_utc"]).pm25.agg(pm25="first", distinct="nunique").reset_index()
    good_hours = unique.loc[unique.distinct.eq(1)].copy()
    start = (good_hours.end_utc.dt.tz_convert(T) - pd.Timedelta(hours=1)).dt.tz_localize(None)
    good_hours["day"] = start.dt.normalize()
    good_hours["quarter"] = start.dt.hour // 6
    assert good_hours.day.ge(pd.Timestamp(START)).all() and good_hours.day.lt(TEST_END_EXCL).all()
    keys = ["station_id", "day"]
    daily = good_hours.groupby(keys).pm25.agg(pm25="mean", hours="size", distinct="nunique")
    bins = good_hours.groupby(keys + ["quarter"]).size().unstack(fill_value=0).reindex(
        columns=range(4), fill_value=0).min(axis=1)
    eligible = daily.hours.ge(18) & daily.distinct.ge(2) & bins.ge(3)
    qc = {"input_hours": len(f), "api_flags": f.qc_state.value_counts(dropna=False).to_dict(),
          "invalid_or_missing_hours": int((~valid).sum()), "same_hour_extra_rows": len(hourly) - len(unique),
          "conflicts": int(unique.distinct.gt(1).sum()), "accepted_hours": len(good_hours),
          "days_before_day_screen": len(daily), "under_18_hours": int(daily.hours.lt(18).sum()),
          "flat_among_ge_18_hours": int((daily.hours.ge(18) & daily.distinct.lt(2)).sum()),
          "poor_diurnal_coverage_among_ge_18_nonflat": int((daily.hours.ge(18) & daily.distinct.ge(2) & bins.lt(3)).sum()),
          "days_after_day_screen": int(eligible.sum())}
    return daily.loc[eligible, ["pm25", "hours"]].reset_index(), qc


def station_history(daily, stations):
    # Eligibility is computed from training data alone.
    prior = daily.loc[daily.day.lt(TEST_START)]
    counts = prior.groupby("station_id").size()
    eligible = stations.loc[stations.station_id.isin(counts.index[counts.ge(MIN_TRAIN_DAYS)])]
    calendar = pd.date_range(START, TEST_END_EXCL - pd.Timedelta(days=1), name="reference_date")
    chunks = []
    for station in eligible.itertuples():
        s = daily.loc[daily.station_id.eq(station.station_id)].set_index("day").reindex(calendar)
        f = s.rename(columns={"pm25": "pm_t", "hours": "ref_hours"})
        for lag in (1, 2, 3, 7, 14):
            f[f"lag_{lag}d"] = f.pm_t.shift(lag)
        for window, minimum in ((3, 2), (7, 4), (14, 7)):
            f[f"mean_{window}d"] = f.pm_t.rolling(window, min_periods=minimum).mean()
            f[f"n_{window}d"] = f.pm_t.notna().rolling(window, min_periods=1).sum()
        f["delta_1d"] = f.pm_t - f.lag_1d
        f = f.assign(station_id=station.station_id, city=station.city,
                     latitude=station.latitude, longitude=station.longitude)
        chunks.append(f.reset_index())
    if not chunks:
        raise ValueError("No station passed the minimum training coverage.")
    return pd.concat(chunks, ignore_index=True), eligible


def load_gfs():
    f = pd.read_parquet(PACKAGE / "data/processed/punjab_archived_gfs_daily.parquet").drop(columns="location_id")
    f[DATE] = pd.to_datetime(f[DATE], format="%Y-%m-%d")
    return f


def make_pairs(history, daily, gfs, h):
    gfs_cols = [c for c in gfs if c.startswith(f"gfs_d{h}_")]
    assert len(gfs_cols) == 10
    targets = daily.rename(columns={"day": DATE, "pm25": OBS, "hours": "target_hours"})
    f = history.loc[history.pm_t.notna()].copy()
    f[DATE] = f.reference_date + pd.Timedelta(days=h)
    f = f.merge(targets, on=["station_id", DATE], validate="one_to_one")
    f = f.merge(gfs[["city", DATE] + gfs_cols], on=["city", DATE], how="left", validate="many_to_one")
    assert f[gfs_cols].notna().all().all(), "Incomplete GFS produces a different comparison sample."
    phase = (f[DATE] - pd.Timestamp("2000-01-01")).dt.days * 2 * np.pi / 365.2425
    weekday = f[DATE].dt.day_of_week * 2 * np.pi / 7
    f["season_sin"], f["season_cos"] = np.sin(phase), np.cos(phase)
    f["weekday_sin"], f["weekday_cos"] = np.sin(weekday), np.cos(weekday)
    f["month"] = f[DATE].dt.month
    return f, gfs_cols


def fit(h, history, daily, gfs):
    f, weather_cols = make_pairs(history, daily, gfs, h)
    train, test = f.loc[f[DATE].lt(TEST_START)], f.loc[f[DATE].ge(TEST_START)].copy()
    assert train[DATE].max() < TEST_START <= test[DATE].min() and test[DATE].max() < TEST_END_EXCL
    assert (f[DATE] - f.reference_date).dt.days.eq(h).all()
    climatology_inputs = daily.loc[daily.day.lt(TEST_START) & daily.station_id.isin(history.station_id)]
    monthly = climatology_inputs.assign(month=climatology_inputs.day.dt.month).groupby(
        ["station_id", "month"]).pm25.agg(median="median", n="size")
    monthly[CLIM] = monthly["median"].where(monthly.n.ge(10))
    test = test.merge(monthly[[CLIM]].reset_index(), on=["station_id", "month"], how="left", validate="many_to_one")
    test[CLIM] = test[CLIM].fillna(test.station_id.map(climatology_inputs.groupby("station_id").pm25.median()))
    test[PERS] = test.pm_t
    change = train[OBS] - train.pm_t
    model_dir = PACKAGE / "models/station_smog_season"
    model_dir.mkdir(exist_ok=True)
    for name, columns in ((HISTORY, HISTORY_COLS), (WEATHER, HISTORY_COLS + weather_cols)):
        estimator = LGBMRegressor(**SETTINGS)
        estimator.fit(train[columns], change)
        test[name] = np.maximum(0, test.pm_t + estimator.predict(test[columns]))
        estimator.booster_.save_model(str(model_dir / f"{name}_{h}d.txt"))
    test["horizon_days"] = h
    columns = ["city", "station_id", "reference_date", DATE, "horizon_days", "ref_hours", "target_hours", OBS, *MODELS]
    return len(train), test[columns]


def interval(f, model, baseline, block, seed):
    paired_error = ((f[model] - f[OBS]).abs() - (f[baseline] - f[OBS]).abs())
    daily = f.assign(diff=paired_error).groupby(DATE).agg(diff=("diff", "sum"), n=("diff", "size"))
    dates = pd.date_range(TEST_START, TEST_END_EXCL - pd.Timedelta(days=1))
    arr = daily.reindex(dates, fill_value=0).to_numpy()
    days = len(dates)
    offsets = np.random.default_rng(seed).integers(0, days - block + 1, size=(4000, (days + block - 1) // block))
    indices = (offsets[..., None] + np.arange(block)).reshape(len(offsets), -1)[:, :days]
    diff, counts = arr[indices].sum(axis=1).T
    return np.percentile(diff[counts > 0] / counts[counts > 0], [2.5, 97.5]).tolist()


def scores(test):
    summary = {"station_days": len(test), "dates": int(test[DATE].nunique()),
               "stations": int(test.station_id.nunique()), "cities": int(test.city.nunique()),
               "first_target": test[DATE].min().strftime("%Y-%m-%d") if len(test) else None,
               "last_target": test[DATE].max().strftime("%Y-%m-%d") if len(test) else None}
    for name in MODELS:
        score = metrics(test, name)
        if score is not None:
            hits, events, fa = (score[k] for k in ("severe_hits", "severe_days", "severe_false_alarms"))
            score["severe_recall_pct"] = 100 * hits / events if events else None
            score["severe_precision_pct"] = 100 * hits / (hits + fa) if hits + fa else None
        summary[name] = score
    return summary


def main():
    stations = pd.DataFrame(roster())
    daily, qc = clean_daily(load_hourly(stations.to_dict("records")))
    history, eligible = station_history(daily, stations)
    gfs = load_gfs()
    report = {"training_start": str(START), "training_end": str((TEST_START - pd.Timedelta(days=1)).date()),
              "test_start": str(TEST_START.date()), "test_end": str((TEST_END_EXCL - pd.Timedelta(days=1)).date()),
              "test_calendar_days": (TEST_END_EXCL - TEST_START).days, "quality_screens": qc,
              "minimum_training_days_for_inclusion": MIN_TRAIN_DAYS, "settings": SETTINGS, "by_horizon": {}}
    prior = daily.loc[daily.day.lt(TEST_START)].groupby("station_id").size()
    labels = stations[["city", "station_id", "station_name", "latitude", "longitude"]].copy()
    labels["accepted_training_days"] = labels.station_id.map(prior).fillna(0).astype(int)
    labels["eligible"] = labels.station_id.isin(eligible.station_id)
    daily.to_parquet(HERE / "screened_station_days.parquet", index=False)
    predictions = []
    for h in HORIZONS:
        train_n, test = fit(h, history, daily, gfs)
        predictions.append(test)
        labels[f"tested_{h}d"] = labels.station_id.map(test.groupby("station_id").size()).fillna(0).astype(int)
        by_city = {c: scores(test.loc[test.city.eq(c)]) for c in CITIES}
        months = pd.period_range(TEST_START, TEST_END_EXCL - pd.Timedelta(days=1), freq="M")
        for city, row in by_city.items():
            subset = test.loc[test.city.eq(city)]
            row["training_eligible_stations"] = int(eligible.city.eq(city).sum())
            row["distinct_targets_by_month"] = {str(m): int(subset.loc[subset[DATE].dt.to_period("M").eq(m), DATE].nunique()) for m in months}
        pooled = scores(test)
        for name in MODELS:
            pooled[name]["equal_city_mae"] = float(np.mean([s[name]["mae"] for s in by_city.values() if s[name] is not None]))
        cmps = ((WEATHER, PERS), (WEATHER, HISTORY), (HISTORY, PERS))
        report["by_horizon"][h] = {"training_pairs": train_n, "pooled": pooled, "cities": by_city,
                                    "by_month": {str(m): scores(test.loc[test[DATE].dt.to_period("M").eq(m)]) for m in months},
                                    "mae_difference_intervals": {
                                        f"{m}_minus_{b}": {k: interval(test, m, b, k, 903+h+k) for k in (7, 14, 21)}
                                        for m, b in cmps}}
    pd.concat(predictions, ignore_index=True).to_parquet(HERE / "test_predictions.parquet", index=False)
    labels.to_json(HERE / "station_coverage.json", orient="records", indent=2)
    (HERE / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
