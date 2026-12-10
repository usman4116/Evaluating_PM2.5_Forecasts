"""Regression tests for observation screening, date alignment, and published scores."""

import json
from math import fsum, isclose
import unittest

import numpy as np
import pandas as pd

from fit_and_test import (
    DATE, HERE, LAG_COLS, OBS, PERS, T, TEST_END_EXCL, TEST_START, WEATHER,
    clean_daily, load_gfs, make_pairs, station_history
)


class StationBenchmarkTests(unittest.TestCase):
    def test_screen_flat_and_poor_diurnal_coverage(self):
        def group(station, slots, flat=False):
            return [(station, pd.Timestamp("2024-10-01", tz=T).tz_convert("UTC")
                     + pd.Timedelta(hours=h+1), "OK", 50 if flat else 50+h) for h in slots]

        rows = group("good", range(24)) + group("missing_block", range(6, 24)) + group("flat", range(24), True)
        rows += [rows[0], (rows[1][0], rows[1][1], rows[1][2], 500)]  # one exact repeat, one conflict
        hourly = pd.DataFrame(rows, columns=["station_id", "end_utc", "qc_state", "pm25"])
        days, qc = clean_daily(hourly)
        self.assertEqual(days.station_id.tolist(), ["good"])
        self.assertEqual(days.hours.tolist(), [23])
        self.assertEqual(days.day.tolist(), [pd.Timestamp("2024-10-01")])
        self.assertEqual(qc["conflicts"], 1)
        self.assertEqual(qc["same_hour_extra_rows"], 2)
        self.assertEqual(qc["flat_among_ge_18_hours"], 1)
        self.assertEqual(qc["poor_diurnal_coverage_among_ge_18_nonflat"], 1)

    def test_held_out_values_do_not_change_training_pairs(self):
        dates = pd.date_range("2025-07-01", "2025-10-04").difference([pd.Timestamp("2025-09-29")])
        prior = pd.DataFrame({"station_id": "site", "day": dates, "pm25": np.arange(len(dates), dtype=float),
                              "hours": 24})
        roster = pd.DataFrame({"city": ["Lahore"], "station_id": ["site"], "latitude": [31.5], "longitude": [74.3]})
        modified = prior.assign(pm25=prior.pm25.where(prior.day.lt(TEST_START), prior.pm25 + 300))
        first, _ = station_history(prior, roster)
        second, _ = station_history(modified, roster)
        self.assertTrue(first.loc[first.reference_date.eq(TEST_START - pd.Timedelta(days=1)), "lag_1d"].isna().item())
        weather = load_gfs()
        for h in (1, 3, 7):
            before, gfs_cols = make_pairs(first, prior, weather, h)
            after, _ = make_pairs(second, modified, weather, h)
            cols = [OBS, *LAG_COLS, *gfs_cols]
            pd.testing.assert_frame_equal(before.loc[before[DATE].lt(TEST_START), cols],
                                          after.loc[after[DATE].lt(TEST_START), cols])

    def test_published_coverage_and_mae(self):
        p = pd.read_parquet(HERE / "test_predictions.parquet")
        j = json.loads((HERE / "results.json").read_text())
        self.assertTrue(p[DATE].between(TEST_START, TEST_END_EXCL, inclusive="left").all())
        self.assertTrue((p[DATE] - p.reference_date).dt.days.eq(p.horizon_days).all())
        self.assertFalse(p.duplicated([DATE, "horizon_days", "station_id"]).any())
        self.assertTrue(p.ref_hours.ge(18).all() and p.target_hours.ge(18).all())
        cases = [(1, 2600, 151, 22.72, 23.43), (3, 2561, 151, 30.74, 37.17), (7, 2532, 150, 44.28, 44.72)]
        for h, n, dates, model, baseline in cases:
            z = p.loc[p.horizon_days.eq(h)]
            self.assertEqual((len(z), z[DATE].nunique()), (n, dates))
            for col, expected in ((WEATHER, model), (PERS, baseline)):
                mae = fsum(abs(a-b) for a, b in zip(z[OBS], z[col], strict=True)) / n
                self.assertEqual(round(mae, 2), expected)
                self.assertTrue(isclose(mae, j["by_horizon"][str(h)]["pooled"][col]["mae"]))
        one = p.loc[p.horizon_days.eq(1)]
        self.assertEqual(int(one.city.eq("Lahore").sum()), 2226)
        self.assertEqual(int((one[OBS] >= 125.5).sum()), 1463)
        self.assertEqual(int(((one[OBS] >= 125.5) & (one[WEATHER] >= 125.5)).sum()), 1313)


if __name__ == "__main__":
    unittest.main()
