"""Fast tests for the compatibility layer; no model weights are loaded."""

import types
import unittest

from plate_app.algorithms import ALGORITHM_MODULES, recognize_image


class AlgorithmAdapterTests(unittest.TestCase):
    def test_all_gui_algorithms_have_a_backend(self):
        self.assertEqual(len(ALGORITHM_MODULES), 3)

    def test_normalizes_legacy_result_lengths(self):
        module = types.SimpleNamespace(
            recognize_plate_with_box=lambda _: ("crop.jpg", "京A12345", (1, 2, 3, 4))
        )
        self.assertEqual(
            recognize_image(module, "image.jpg"),
            ("crop.jpg", "京A12345", (1, 2, 3, 4), ""),
        )

    def test_uses_two_value_legacy_api_when_box_api_is_absent(self):
        module = types.SimpleNamespace(recognize_plate=lambda _: ("crop.jpg", "京A12345"))
        self.assertEqual(
            recognize_image(module, "image.jpg"),
            ("crop.jpg", "京A12345", None, ""),
        )


if __name__ == "__main__":
    unittest.main()
