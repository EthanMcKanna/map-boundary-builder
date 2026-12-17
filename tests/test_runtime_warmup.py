import unittest
from unittest.mock import patch

from map_boundary_builder.runtime_warmup import prewarm_generation_runtime, warm_segmentation_runtime


class RuntimeWarmupTests(unittest.TestCase):
    def test_warm_segmentation_runtime_extracts_the_fill(self) -> None:
        profile = warm_segmentation_runtime()

        self.assertIn(profile["engine"], {"model", "auto-fill-fallback"})
        self.assertEqual(profile["contour_count"], 1)
        self.assertGreater(profile["coverage_ratio"], 0.1)
        self.assertGreater(profile["confidence"], 0.5)

    def test_prewarm_generation_runtime_reports_segmentation_warmup(self) -> None:
        with (
            patch("map_boundary_builder.alignment.table", side_effect=([1, 2, 3], [1], [1, 2])) as names,
            patch("map_boundary_builder.atlas.entries", return_value={"Austin": {}}),
            patch("map_boundary_builder.atlas.index") as index,
            patch("map_boundary_builder.atlas.fine_index") as fine_index,
            patch(
                "map_boundary_builder.runtime_warmup.warm_segmentation_runtime",
                return_value={"engine": "model", "contour_count": 1},
            ) as warm_segmentation,
            patch("map_boundary_builder.reader.warm_reader", return_value=True) as warm_ocr,
        ):
            profile = prewarm_generation_runtime()

        self.assertEqual(profile["status"], "ok")
        self.assertEqual(profile["place_name_entries"], 3)
        self.assertEqual(profile["local_name_entries"], 1)
        self.assertEqual(profile["atlas_entries"], 1)
        self.assertEqual([c.args[0] for c in names.call_args_list], ["places", "local", "neighborhoods"])
        index.assert_called_once_with()
        fine_index.assert_called_once_with()
        self.assertTrue(profile["segmentation_warmed"])
        self.assertEqual(profile["segmentation_engine"], "model")
        self.assertEqual(profile["segmentation_contour_count"], 1)
        self.assertIn("segmentation_s", profile)
        self.assertTrue(profile["reader_warmed"])
        warm_segmentation.assert_called_once_with()
        warm_ocr.assert_called_once_with()
