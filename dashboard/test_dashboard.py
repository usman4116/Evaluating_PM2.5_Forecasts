"""Check the dashboard against the saved evaluations, including filter changes."""
import json
from pathlib import Path
import unittest

import pandas as pd
from streamlit.testing.v1 import AppTest

from evidence import (AUDIT_DIR, CITIES, COMMON_BASE, ENSEMBLE, HORIZONS, LGBM_GFS, LGBM_HISTORY,
                      MONTH_MEDIAN, OBS, PERSIST, ROOT, WB, load_evidence, score, subset)

HERE = Path(__file__).resolve().parent


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = load_evidence()
        cls.a = json.loads((AUDIT_DIR / "results.json").read_text())["primary"]["pooled"]["horizons"]

    def check_score(self, live, archived):
        self.assertAlmostEqual(live.mae, archived["mae"], places=10)
        self.assertAlmostEqual(live.rmse, archived["rmse"], places=10)
        self.assertAlmostEqual(live.category_pct, archived["exact_category_pct"], places=10)
        self.assertEqual(live.hits, archived["severe_hits"])
        self.assertEqual(live.severe_n, archived["severe_days"])
        self.assertEqual(live.false_alarms, archived["severe_false_alarms"])

    def test_against_archived_results_at_all_leads(self):
        for h in HORIZONS:
            audit = self.a[str(h)]
            city = subset(self.d["city"], h)
            common = subset(self.d["common"], h)
            self.assertEqual((len(city), len(common)), (audit["matched"], audit["paired_count"]))
            self.check_score(score(city, ENSEMBLE), audit["metrics"][ENSEMBLE])
            self.check_score(score(city, ENSEMBLE, WB), audit["ensemble_against_wb_on_observation_matched_rows"])
            self.check_score(score(common, ENSEMBLE), audit["paired_metrics"][ENSEMBLE])
            self.check_score(score(common, COMMON_BASE), audit["paired_metrics"][COMMON_BASE])
            tests = self.d["station_stats"]["by_horizon"][str(h)]["pooled"]
            station = subset(self.d["station"], h)
            self.assertEqual(len(station), tests["station_days"])
            for name in [LGBM_GFS, LGBM_HISTORY, PERSIST, MONTH_MEDIAN]:
                self.check_score(score(station, name), tests[name])

    def test_no_double_count_and_target_alignment(self):
        for name in ("city", "common", "station"):
            f = self.d[name]
            id_col = "station_id" if name == "station" else "city"
            self.assertFalse(f.duplicated([id_col, "horizon_days", "target_date"]).any())
            self.assertTrue(((f.target_date - f.reference_date).dt.days == f.horizon_days).all())
        self.assertEqual(set(self.d["city"].city), set(CITIES))
        self.assertIsNone(score(subset(self.d["station"], 1, "Sargodha"), LGBM_GFS))

    def test_severe_threshold_and_category_edges(self):
        x = pd.DataFrame({OBS: [125.499, 125.5, 225.5, 35.5], "pred": [125.5, 125.499, 225.499, 35.59]})
        s = score(x, "pred")
        self.assertEqual((s.hits, s.misses, s.false_alarms, s.category_pct), (1, 1, 1, 25.))

    def test_full_world_bank_panel_headline(self):
        f = pd.read_parquet(ROOT / "data/processed/v2_pm25_predictions_val_test.parquet")
        d = f.loc[f.split.eq("test") & f.horizon_days.eq(1)]
        result = score(d, "pred_V2_Ensemble", "actual_pm25")
        self.assertEqual((result.n, round(result.category_pct, 1), round(result.rmse, 2)), (4420, 65.6, 17.94))


class DashboardTests(unittest.TestCase):
    def test_views_and_filter_states(self):
        at = AppTest.from_file(str(HERE / "app.py"), default_timeout=20).run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.get("plotly_chart")), 2)
        at.radio(key="page").set_value("Seven-city audit").run()
        self.assertFalse(at.exception)
        values = {m.label: m.value for m in at.metric}
        self.assertEqual(values["Category match · World Bank"], "71.1%")
        self.assertEqual(values["Category match · ground"], "38.6%")
        self.assertEqual(values["Matched city-days"], "1,236")
        at.selectbox(key="audit_city").set_value("Lahore").run()
        self.assertFalse(at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Matched city-days"], "221")
        at.selectbox(key="audit_lead").set_value(7).run()
        self.assertFalse(at.exception)

        at.radio(key="page").set_value("Station model").run()
        self.assertFalse(at.exception)
        values = {m.label: m.value for m in at.metric}
        self.assertEqual(values["Matched station-days"], "2,561")
        self.assertTrue(values["Average absolute error"].startswith("30.74 "))
        at.selectbox(key="station_lead").set_value(1).run()
        self.assertFalse(at.exception)
        self.assertEqual({m.label: m.value for m in at.metric}["Category match"], "75.9%")

        at.selectbox(key="station_city").set_value("Lahore").run()
        selected_site = subset(load_evidence()["station"], 1, "Lahore").station_id.iloc[0]
        at.selectbox(key="station_site").set_value(selected_site).run()
        self.assertFalse(at.exception)
        self.assertLess(int({m.label: m.value for m in at.metric}["Matched station-days"]), 151)
        at.selectbox(key="station_city").set_value("Faisalabad").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Only 1" in warning.value for warning in at.warning))
        at.selectbox(key="station_city").set_value("Sargodha").run()
        self.assertFalse(at.exception)
        self.assertTrue(any("No eligible" in warning.value for warning in at.warning))
        self.assertEqual(len(at.metric), 0)


if __name__ == "__main__":
    unittest.main()
