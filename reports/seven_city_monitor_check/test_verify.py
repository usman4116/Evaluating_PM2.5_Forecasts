"""Check hour-ending alignment, same-station matching and published headline metrics."""

from math import isclose
import unittest

import pandas as pd

from verify import HERE, match, local_observation_day


class VerificationTests(unittest.TestCase):
    def test_hour_ending_midnight(self):
        utc = pd.Series(pd.to_datetime(["2026-01-01T19:00:00Z", "2026-01-01T20:00:00Z"], utc=True))
        self.assertEqual(local_observation_day(utc).dt.strftime("%Y-%m-%d").tolist(), ["2026-01-01", "2026-01-02"])

    def test_composition_of_persistence_reference(self):
        ref, target = pd.to_datetime(["2026-03-01", "2026-03-02"])
        forecasts = pd.DataFrame([{"city": "Lahore", "reference_date": ref, "target_date": target, "horizon_days": 1}])
        daily = pd.DataFrame([("Lahore", "a", ref, 30), ("Lahore", "a", target, 40), ("Lahore", "b", target, 100)],
                             columns=["city", "station_id", "day", "measured_pm25"])
        all_targets, pairs = match(forecasts, daily)
        self.assertEqual(all_targets["observed_target_pm25"].item(), 70)
        self.assertEqual(pairs["paired_stations"].item(), 1)
        self.assertEqual(pairs["observed_reference_pm25"].item(), 30)
        self.assertEqual(pairs["observed_target_pm25"].item(), 40)

    def test_headlines_on_saved_pairs(self):
        full = pd.read_parquet(HERE / "matched_forecasts.parquet")
        paired = pd.read_parquet(HERE / "paired_persistence_forecasts.parquet")
        category_bounds = (9.1, 35.5, 55.5, 125.5, 225.5)
        next_day = full.loc[full["horizon_days"].eq(1)]
        self.assertEqual(next_day.groupby("city").size().to_dict(),
                         {"Faisalabad": 75, "Gujranwala": 185, "Lahore": 221, "Multan": 216,
                          "Rawalpindi": 221, "Sargodha": 107, "Sialkot": 211})
        errors, agreements, agreements_proxy, hits, severe = [], 0, 0, 0, 0
        for r in next_day.itertuples():
            a, b, proxy = r.ensemble_pm25, r.observed_target_pm25, r.world_bank_target_pm25
            self.assertEqual((r.target_date - r.reference_date).days, 1)
            errors.append(abs(a - b))
            agreements += all((a >= k) == (b >= k) for k in category_bounds)
            agreements_proxy += all((a >= k) == (proxy >= k) for k in category_bounds)
            hits += a >= 125.5 and b >= 125.5
            severe += b >= 125.5
        self.assertEqual((agreements, agreements_proxy, hits, severe), (477, 879, 12, 124))
        self.assertTrue(isclose(sum(errors) / len(errors), 28.665893298119055))
        for h, count in zip((1, 3, 7), (1187, 1162, 1147), strict=True):
            subset = paired.loc[paired["horizon_days"].eq(h)]
            self.assertEqual(len(subset), count)
            vals = [(abs(r.ensemble_pm25 - r.observed_target_pm25),
                     abs(r.observed_reference_pm25 - r.observed_target_pm25)) for r in subset.itertuples()]
            ensemble, persistence = map(sum, zip(*vals, strict=True))
            self.assertLess(persistence, ensemble)
            if h == 1:
                self.assertEqual((round(ensemble / count, 2), round(persistence / count, 2)), (29.14, 16.37))


if __name__ == "__main__":
    unittest.main()
