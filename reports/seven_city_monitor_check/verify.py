"""Match frozen 2026 forecasts to local-calendar-day PAQI ground measurements."""

import json

import numpy as np
import pandas as pd

from fetch_hawanama import END, HERE, PACKAGE, START, load_report, requests_for, roster, study_cities, validate_report

DATE = "target_date"
HORIZONS = (1, 3, 7)
CITIES = [r["city"] for r in study_cities()]
MODEL = "ensemble_pm25"
WB = "world_bank_target_pm25"
WB_PERS = "world_bank_reference_pm25"
PERS = "observed_reference_pm25"
OBS = "observed_target_pm25"
T = "Asia/Karachi"
THRESHOLDS = (9.1, 35.5, 55.5, 125.5, 225.5)


def prepare_hourly():
    stations = pd.DataFrame(roster())
    frames = []
    for name, ids, day, stop in requests_for(stations.to_dict("records")):
        response = load_report(name)
        validate_report(response, ids, day, stop)
        if response["rows"]:
            f = pd.DataFrame(response["rows"])
            f["end_utc"] = pd.to_datetime(f["timestamp_utc"], utc=True)
            lower = pd.Timestamp(f"{day}T01:00:00", tz=T)
            upper = pd.Timestamp(f"{stop}T01:00:00", tz=T)
            assert f["end_utc"].between(lower, upper, inclusive="left").all()
            assert f["station_id"].isin(ids).all()
            assert f["end_utc"].eq(pd.to_datetime(f["timestamp_pk"], utc=True)).all()
            frames.append(f)
    hourly = pd.concat(frames, ignore_index=True).merge(
        stations[["station_id", "city"]], on="station_id", validate="many_to_one")
    return hourly, stations


def local_observation_day(end_utc):
    return (end_utc.dt.tz_convert(T) - pd.Timedelta(hours=1)).dt.tz_localize(None).dt.normalize()


def aggregate(hourly, min_hours):
    assert min_hours in (18, 24)
    f = hourly.copy()
    f["pm25"] = pd.to_numeric(f["pm25"], errors="coerce")
    exact_hour = f["end_utc"].eq(f["end_utc"].dt.floor("h"))
    flags_ok = f["qc_state"].isin(["OK", "raw"])
    values_ok = f["pm25"].between(0, 2000)
    good = f.loc[exact_hour & flags_ok & values_ok].copy()
    keys = ["city", "station_id", "end_utc"]
    # Collapse identical duplicates; exclude conflicts instead of arbitrarily picking a value.
    hourly_unique = good.groupby(keys)["pm25"].agg(["first", "nunique"]).reset_index()
    clean = hourly_unique.loc[hourly_unique["nunique"].eq(1)].copy()
    clean["day"] = local_observation_day(clean["end_utc"])
    assert clean["day"].between(pd.Timestamp(START), pd.Timestamp(END), inclusive="left").all()
    days = clean.groupby(["city", "station_id", "day"])["first"].agg(
        measured_pm25="mean", valid_hours="size").reset_index()
    assert days["valid_hours"].between(1, 24).all()
    stats = {"rows": len(f), "qc_states": {str(k): int(v) for k, v in f["qc_state"].value_counts(dropna=False).items()},
             "non_hour_aligned": int((~exact_hour).sum()), "failed_qc": int((~flags_ok).sum()),
             "invalid_or_missing_pm25": int((~values_ok).sum()),
             "extra_duplicate_hour_rows": len(good) - len(hourly_unique),
             "conflicting_hours_removed": int(hourly_unique["nunique"].gt(1).sum()),
             "usable_hours": len(clean), "station_days_below_threshold": int(days["valid_hours"].lt(min_hours).sum())}
    return days.loc[days["valid_hours"].ge(min_hours)].reset_index(drop=True), stats


def forecasts():
    cols = ["split", "date", DATE, "city", "horizon_days", "actual_pm25", "pred_V2_Ensemble", "pred_Persistence"]
    source = PACKAGE / "data/processed/v2_pm25_predictions_val_test.parquet"
    f = pd.read_parquet(source, columns=cols)
    f = f.loc[f["split"].eq("test") & f["city"].isin(CITIES)].drop(columns="split").rename(columns={
        "date": "reference_date", "actual_pm25": WB, "pred_V2_Ensemble": MODEL, "pred_Persistence": WB_PERS})
    for col in ("reference_date", DATE):
        f[col] = pd.to_datetime(f[col], format="%Y-%m-%d")
    assert (f[DATE] - f["reference_date"]).dt.days.eq(f["horizon_days"]).all()
    assert not f.duplicated(["city", DATE, "horizon_days"]).any()
    assert f.groupby(["city", "horizon_days"]).size().eq(221).all()
    assert len(f) == 221 * len(CITIES) * len(HORIZONS)
    assert np.isfinite(f[[WB, MODEL, WB_PERS]]).all().all()
    return f


def match(f, daily):
    city_days = daily.groupby(["city", "day"]).agg(
        observed_target_pm25=("measured_pm25", "mean"), target_stations=("station_id", "size")
    ).reset_index().rename(columns={"day": DATE})
    matched = f.merge(city_days, on=["city", DATE], validate="many_to_one")
    # Persistence is the reference-day average of exactly the same station IDs
    # used in the paired target. The other predictions are rescored on these rows.
    target = daily.rename(columns={"day": DATE, "measured_pm25": "target_station_pm25"})
    ref = daily.rename(columns={"day": "reference_date", "measured_pm25": "reference_station_pm25"})
    key = ["city", DATE, "horizon_days"]
    station_pairs = f[["city", DATE, "reference_date", "horizon_days"]].merge(
        target[["city", DATE, "station_id", "target_station_pm25"]], on=["city", DATE])
    station_pairs = station_pairs.merge(
        ref[["city", "reference_date", "station_id", "reference_station_pm25"]],
        on=["city", "reference_date", "station_id"], validate="many_to_one")
    paired_days = station_pairs.groupby(key).agg(
        observed_target_pm25=("target_station_pm25", "mean"),
        observed_reference_pm25=("reference_station_pm25", "mean"),
        paired_stations=("station_id", "size")).reset_index()
    pairs = f.merge(paired_days, on=key, validate="one_to_one")
    assert len(pairs) <= len(matched)
    return matched, pairs


def metrics(f, pred, obs=OBS):
    if f.empty:
        return None
    p, o = f[pred].to_numpy(), f[obs].to_numpy()
    error = p - o
    p_class = np.searchsorted(THRESHOLDS, np.floor(p * 10) / 10, side="right")
    o_class = np.searchsorted(THRESHOLDS, np.floor(o * 10) / 10, side="right")
    p_event, o_event = p_class >= 4, o_class >= 4
    return {"mae": float(np.mean(abs(error))), "rmse": float(np.sqrt(np.mean(error**2))),
            "bias": float(np.mean(error)), "exact_category_pct": float(np.mean(p_class == o_class) * 100),
            "severe_hits": int((p_event & o_event).sum()), "severe_days": int(o_event.sum()),
            "severe_false_alarms": int((p_event & ~o_event).sum())}


def rmse_interval(f, base, seed):
    """Joint moving-block resampling over calendar dates, including empty dates."""
    if f[DATE].nunique() < 28:
        return None
    x = f.assign(m_sq=(f[MODEL] - f[OBS])**2, b_sq=(f[base] - f[OBS])**2)
    daily = x.groupby(DATE).agg(m=("m_sq", "sum"), b=("b_sq", "sum"), n=(OBS, "size"))
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)
    arr = daily.to_numpy()
    days, block, nrep = len(arr), 14, 4000
    rng = np.random.default_rng(seed)
    offsets = rng.integers(0, days-block+1, size=(nrep, (days+block-1)//block))
    indices = (offsets[:, :, None] + np.arange(block)).reshape(nrep, -1)[:, :days]
    m, b, counts = arr[indices].sum(axis=1).T
    use = counts > 0
    diff = np.sqrt(m[use] / counts[use]) - np.sqrt(b[use] / counts[use])
    return np.percentile(diff, [2.5, 97.5]).tolist()


def summaries(f, matches, pairs, daily, stations, include_intervals):
    results = {}
    for name in [*CITIES, "pooled"]:
        def select(frame):
            return frame if name == "pooled" else frame.loc[frame["city"].eq(name)]
        r = {"stations_in_roster": len(select(stations)),
             "stations_used": int(select(daily)["station_id"].nunique()),
             "eligible_station_days": len(select(daily)), "horizons": {}}
        for h in HORIZONS:
            original, m, p = [select(x.loc[x["horizon_days"].eq(h)]) for x in (f, matches, pairs)]
            scored = {k: metrics(m, k) for k in (MODEL, WB, WB_PERS)}
            paired_scores = {k: metrics(p, k) for k in (MODEL, WB, WB_PERS, PERS)}
            by_city = m.assign(error=(m[MODEL] - m[OBS]).abs()).groupby("city")["error"].mean()
            r["horizons"][h] = {
                "available_forecasts": len(original),
                "matched": len(m), "matched_first": m[DATE].min().strftime("%Y-%m-%d") if len(m) else None,
                "matched_last": m[DATE].max().strftime("%Y-%m-%d") if len(m) else None,
                "matched_by_month": {str(k): int(v) for k, v in m[DATE].dt.to_period("M").value_counts().sort_index().items()},
                "stations_per_matched_day_median": float(m["target_stations"].median()) if len(m) else None,
                "mean_observed_pm25": float(m[OBS].mean()) if len(m) else None,
                "metrics": scored, "equal_city_ensemble_mae": float(by_city.mean()) if len(m) else None,
                "ensemble_against_wb_on_observation_matched_rows": metrics(m, MODEL, WB),
                "ensemble_vs_wb_target_rmse_diff_interval": rmse_interval(m, WB, 1300+h) if name == "pooled" and include_intervals else None,
                "paired_count": len(p), "paired_metrics": paired_scores,
                "ensemble_vs_observed_persistence_rmse_diff_interval": rmse_interval(p, PERS, 2300+h) if name == "pooled" and include_intervals else None,
            }
        results[name] = r
    return results


def main():
    hourly, stations = prepare_hourly()
    f = forecasts()
    primary, qc = aggregate(hourly, 18)
    strict, strict_qc = aggregate(hourly, 24)
    matched, pairs = match(f, primary)
    strict_matched, strict_pairs = match(f, strict)
    assert set(primary["station_id"]).issubset(set(stations["station_id"]))
    assert set(strict["station_id"]).issubset(set(primary["station_id"]))
    assert len(strict_matched) <= len(matched)
    station_usage = primary.groupby("station_id").agg(
        qualifying_days=("day", "size"), first_day=("day", "min"), last_day=("day", "max")).reset_index()
    stations.merge(station_usage, on="station_id", how="left", validate="one_to_one").to_json(
        HERE / "station_inventory.json", orient="records", date_format="iso", indent=2)
    primary.to_parquet(HERE / "station_day_pm25.parquet", index=False)
    matched.to_parquet(HERE / "matched_forecasts.parquet", index=False)
    pairs.to_parquet(HERE / "paired_persistence_forecasts.parquet", index=False)
    result = {"coverage_window": [str(START), str(END)], "window_end_is_exclusive": True, "qc_primary": qc,
              "qc_strict": strict_qc, "primary_min_hours": 18, "strict_min_hours": 24,
              "primary": summaries(f, matched, pairs, primary, stations, include_intervals=True),
              "strict": summaries(f, strict_matched, strict_pairs, strict, stations, include_intervals=False)}
    (HERE / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
