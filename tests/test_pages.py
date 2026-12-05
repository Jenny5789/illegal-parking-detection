"""감지 로그 정렬 / 캡처 경로 테스트."""

import unittest

import pandas as pd

from helpers import detector

from log_sort import SORT_OPTIONS, sort_events


class LogsSortTest(unittest.TestCase):
    def test_each_sort_option_matches_its_label(self):
        df = pd.DataFrame({"track_id": [1, 2, 3], "seconds": [10, 30, 20], "still_duration_sec": [50, 20, 90]})
        expected = {"감지 시점 늦은 순": [2, 3, 1], "감지 시점 빠른 순": [1, 3, 2], "정지시간 긴 순": [3, 1, 2]}
        self.assertEqual(list(SORT_OPTIONS), list(expected))
        for option, order in expected.items():
            self.assertEqual(sort_events(df, option)["track_id"].tolist(), order, option)


class CapturePathTest(unittest.TestCase):
    def test_relative_capture_path_resolves_from_project_root(self):
        self.assertEqual(detector.resolve_capture_path("runs/a.jpg"), detector.BASE_DIR / "runs" / "a.jpg")
        self.assertIsNone(detector.resolve_capture_path(float("nan")))


if __name__ == "__main__":
    unittest.main()
