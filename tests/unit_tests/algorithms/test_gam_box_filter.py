import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
from openpyxl import load_workbook
import pandas as pd

from boxing_artemis.algorithms.gam_box_filter.model import predict
from boxing_artemis.algorithms.gam_box_filter.features import extract_sample, read_fusion
from boxing_artemis.algorithms.gam_box_filter.pipeline import run_filter


class FilterTests(unittest.TestCase):
    def test_feature_values_match_original_experiment(self):
        state_path = os.environ.get("GAM_FILTER_PARITY_FILES")
        if not state_path:
            self.skipTest("Set GAM_FILTER_PARITY_FILES to the original experiment output directory")
        state = Path(state_path)
        base = Path(r"\\linfile1\Groups\Artemis_DF\TestCases_PilotStudies\P66\18849\12WICPON")
        name = "12WICPON_7542"
        geometry_path = state / "p66_fusion_model_comparison" / "box_predictions_and_coordinates.csv"
        predictions_path = state / "mfl_fcontrast_nonnoth_comparison" / "selected_samples_all_box_predictions.csv"
        if not geometry_path.exists() or not (base / "fusion" / f"{name}.csv").exists():
            self.skipTest("Original experiment data not available")
        geometry = pd.read_csv(geometry_path)
        geometry = geometry[(geometry["sample"] == name) & (geometry["limit"] == 5) & geometry.evaluated]
        expected = pd.read_csv(predictions_path)
        expected = expected[(expected["sample"] == name) & (expected["limit"] == 5)].set_index("source_csv_line")
        boxes = pd.DataFrame({
            "ID": geometry.source_csv_line.astype(int),
            "DISTANCE": geometry.distance, "x1": geometry.end,
            "ANGLE": geometry.angle, "WIDTH": geometry.width,
        })
        image, axial, circ = read_fusion(base / "fusion" / f"{name}.csv")
        mfl = np.load(base / "mfla" / "interpolate" / f"{name}.npy")
        cf = np.load(base / "segformer" / "cf_mask" / f"{name}.npy").astype(bool)
        ro = np.load(base / "segformer" / "ro_mask" / f"{name}.npy").astype(bool)
        result = pd.DataFrame(extract_sample(image, axial, circ, mfl, cf, ro, boxes)).set_index("box_id")
        self.assertEqual(set(result.index), set(expected.index))
        for field in ["peak", "mean", "sd_cf_peak", "sd_ro_peak", "cf_frac", "ro_frac", "area",
                      "n_axial", "n_width", "peak_over_mean", "peak_deb", "mean_deb", "ring_z",
                      "peak_minus_cf", "mfl_max_z", "mfl_min_z", "mfl_range_z", "mfl_std_z", "mfl_ring_z"]:
            np.testing.assert_allclose(result[field], expected.loc[result.index, field],
                                       rtol=1e-8, atol=1e-8, equal_nan=True, err_msg=field)

    def test_inclusive_peak_protection_after_model_scoring(self):
        model = {"features": [], "clip": {}, "training_medians": {}, "knots": {},
                 "beta": [1], "threshold": 0}
        score, model_removed, final = predict(pd.DataFrame({"peak": [24, 25, 26]}), model)
        np.testing.assert_array_equal(score, [1, 1, 1])
        np.testing.assert_array_equal(model_removed, [True, True, True])
        np.testing.assert_array_equal(final, [True, False, False])

    def test_aggregation_and_missing_input_are_explicit(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ["fusion", "mfla", "mask/cf_mask", "mask/ro_mask"]:
                (root / folder).mkdir(parents=True)
            for sample in ["a", "b"]:
                (root / "fusion" / f"{sample}.csv").touch()
                np.save(root / "mfla" / f"{sample}.npy", np.ones((3, 3)))
                np.save(root / "mask" / "cf_mask" / f"{sample}.npy", np.ones((3, 3), dtype=bool))
                np.save(root / "mask" / "ro_mask" / f"{sample}.npy", np.ones((3, 3), dtype=bool))
            exchange = root / "exchange.dbf"
            exchange.touch()
            boxes = pd.DataFrame({"ID": ["A", "B"], "DISTANCE": [0.0, 0.1],
                                  "LENGTH": [1, 1], "ANGLE": [0, 0], "WIDTH": [1, 1],
                                  "x1": [0.001, 0.101]})
            model = {"training_projects": "test", "limit_pct": 8, "threshold": 1}

            def extraction(image, axial, circ, mfl, cf, ro, overlapping):
                return [{"box_id": box_id, "peak": 10.0, "mean": 5.0, "area": 4}
                        for box_id in overlapping.ID]

            def scoring(features, unused_model):
                model_removed = np.ones(len(features), dtype=bool)
                final = np.array([not (r.box_id == "A" and r.sample == "b")
                                  for r in features.itertuples()])
                return np.full(len(features), 2.0), model_removed, final

            with patch("boxing_artemis.algorithms.gam_box_filter.pipeline.load_exchange", return_value=boxes), \
                 patch("boxing_artemis.algorithms.gam_box_filter.pipeline.load_model", return_value=model), \
                 patch("boxing_artemis.algorithms.gam_box_filter.pipeline.read_fusion",
                       return_value=(np.ones((3, 3)), np.array([0, 0.5, 1]), np.array([0, 120, 240]))), \
                 patch("boxing_artemis.algorithms.gam_box_filter.pipeline.extract_sample", side_effect=extraction), \
                 patch("boxing_artemis.algorithms.gam_box_filter.pipeline.predict", side_effect=scoring):
                out = root / "first.xlsx"
                run_filter(root / "mfla", root / "fusion", exchange, root / "mask", out)
                workbook = load_workbook(out, read_only=True, data_only=True)
                rows = list(workbook["BoxResults_1"].iter_rows(max_col=2, values_only=True))
                self.assertEqual(rows[0], ("box_id", "filtered"))
                result = {row[0]: row for row in rows[1:]}
                self.assertFalse(result["A"][1])
                self.assertTrue(result["B"][1])
                details = list(workbook["BoxDetails_1"].values)
                self.assertEqual(details[0], ("box_id", "status", "evaluated_windows",
                                              "unevaluated_windows", "model_removed_windows", "removed_windows"))
                self.assertTrue(all(row[1] == "evaluated" for row in details[1:]))
                workbook.close()
                (root / "mfla" / "b.npy").unlink()
                out = root / "second.xlsx"
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    run_filter(root / "mfla", root / "fusion", exchange, root / "mask", out)
                self.assertTrue(any("skipped" in str(w.message) for w in caught))
                workbook = load_workbook(out, read_only=True, data_only=True)
                rows = list(workbook["BoxResults_1"].iter_rows(max_col=2, values_only=True))
                self.assertEqual(rows[0], ("box_id", "filtered"))
                self.assertTrue(all(row[1] is None for row in rows[1:]))
                details = list(workbook["BoxDetails_1"].values)
                self.assertTrue(all(row[1] == "incomplete" for row in details[1:]))
                self.assertEqual(len(list(workbook["SampleIssues_1"].values)), 2)
                workbook.close()


if __name__ == "__main__":
    unittest.main()
