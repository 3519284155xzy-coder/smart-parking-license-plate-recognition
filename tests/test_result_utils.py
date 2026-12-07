"""Pure result-normalization tests with no GUI or model dependencies."""

import unittest

from plate_app.result_utils import is_successful_plate_text, normalize_result


class ResultUtilsTests(unittest.TestCase):
    def test_normalizes_supported_result_lengths(self):
        self.assertEqual(
            normalize_result(("crop.jpg", "京A12345", (1, 2, 3, 4), "蓝牌")),
            ("crop.jpg", "京A12345", (1, 2, 3, 4), "蓝牌"),
        )
        self.assertEqual(
            normalize_result(("crop.jpg", "京A12345", (1, 2, 3, 4))),
            ("crop.jpg", "京A12345", (1, 2, 3, 4), ""),
        )
        self.assertEqual(
            normalize_result(("crop.jpg", "京A12345")),
            ("crop.jpg", "京A12345", None, ""),
        )

    def test_rejects_common_failure_messages(self):
        for message in (
            "",
            "未检测到车牌",
            "检测失败",
            "识别失败: bad image",
            "未识别到有效字符",
        ):
            with self.subTest(message=message):
                self.assertFalse(is_successful_plate_text(message))

    def test_streaming_rejects_transient_messages(self):
        self.assertFalse(is_successful_plate_text("车辆移动中...", streaming=True))
        self.assertTrue(is_successful_plate_text("车辆移动中..."))
        self.assertTrue(is_successful_plate_text("京A12345", streaming=True))


if __name__ == "__main__":
    unittest.main()
