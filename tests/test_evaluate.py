"""평가 스크립트 채점 규칙 테스트."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate import evaluate  # noqa: E402


def gt(start, end):
    return {"vehicle_desc": "", "start_sec": start, "end_sec": end}


def preds(*seconds):
    return [{"track_id": str(i), "seconds": s} for i, s in enumerate(seconds)]


class EvaluateTest(unittest.TestCase):
    def test_duplicate_detections_count_as_false_positives(self):
        r = evaluate([gt(0, 30)], preds(10, 15, 20), still_seconds=10, tolerance=3)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 2, 0))

    def test_one_detection_cannot_match_two_intervals(self):
        r = evaluate([gt(0, 30), gt(0, 30)], preds(10), still_seconds=10, tolerance=3)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (1, 0, 1))

    def test_overlapping_intervals_are_matched_optimally(self):
        r = evaluate([gt(0, 60), gt(0, 25)], preds(12, 50), still_seconds=10, tolerance=3)
        self.assertEqual((r["tp"], r["fp"], r["fn"]), (2, 0, 0))


if __name__ == "__main__":
    unittest.main()
