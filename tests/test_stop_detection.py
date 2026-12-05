"""정지 판단 가상 테스트 (10fps, 정지 기준 10초)."""

import unittest

from helpers import FPS, detector, run_scenario

CAR = (100, 100, 220, 180)           # 정지 차량 박스
CAR_HIDDEN = (100, 140, 220, 180)    # 위쪽 절반이 가려진 박스 (면적 50%)
ROI = [[[50, 50], [300, 50], [300, 250], [50, 250]]]


def sec(s):
    return int(s * FPS)


def duration(row):
    return float(row["still_duration_sec"])


class BasicStopTest(unittest.TestCase):
    def test_long_stop_is_flagged_once(self):
        events = run_scenario(sec(20), lambda f: {1: CAR})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 20, delta=0.5)

    def test_short_stop_is_ignored(self):
        events = run_scenario(sec(8), lambda f: {1: CAR})
        self.assertEqual(events, [])

    def test_moving_car_is_ignored(self):
        events = run_scenario(sec(20), lambda f: {1: (f * 3, 100, f * 3 + 120, 180)})
        self.assertEqual(events, [])

    def test_full_disappearance_keeps_stop_time(self):
        events = run_scenario(sec(20), lambda f: {} if sec(5) <= f < sec(7) else {1: CAR})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 20, delta=0.5)

    def test_id_switch_after_occlusion_keeps_stop_time(self):
        def script(f):
            if f < sec(6):
                return {1: CAR}
            return {} if f < sec(8) else {2: CAR}

        events = run_scenario(sec(20), script)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 20, delta=0.5)


class PartialOcclusionTest(unittest.TestCase):
    def test_short_partial_occlusion_keeps_stop_time(self):
        events = run_scenario(sec(20), lambda f: {1: CAR_HIDDEN if sec(5) <= f < sec(7) else CAR})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 20, delta=0.5)

    def test_sustained_partial_occlusion_does_not_freeze_judgement(self):
        events = run_scenario(sec(25), lambda f: {1: CAR if f < sec(5) else CAR_HIDDEN})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 25, delta=0.5)

    def test_recovery_after_long_occlusion_does_not_reset(self):
        events = run_scenario(sec(30), lambda f: {1: CAR_HIDDEN if sec(5) <= f < sec(15) else CAR})
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 30, delta=0.5)


class EventEndTest(unittest.TestCase):
    def test_leaving_roi_closes_event(self):
        """15초 정차 후 ROI 밖으로 이동 -> 같은 자리에 들어온 다음 차는 별도 이벤트."""
        outside = (400, 100, 520, 180)

        def script(f):
            cars = {1: CAR if f < sec(15) else outside}
            if f >= sec(16):
                cars[2] = CAR
            return cars

        events = run_scenario(sec(35), script, roi_polygons=ROI)
        self.assertEqual(len(events), 2)
        self.assertAlmostEqual(duration(events[0]), 15, delta=0.5)

    def test_roi_jitter_does_not_split_event(self):
        outside = (400, 100, 520, 180)
        events = run_scenario(
            sec(20), lambda f: {1: outside if sec(12) <= f < sec(12) + 3 else CAR}, roi_polygons=ROI,
        )
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(duration(events[0]), 20, delta=0.5)

    def test_vanished_car_does_not_absorb_later_car(self):
        """15초 정차한 차가 사라지고 30초 뒤 같은 자리에 온 차는 별도 이벤트."""

        def script(f):
            if f < sec(15):
                return {1: CAR}
            return {2: CAR} if f >= sec(45) else {}

        events = run_scenario(sec(60), script)
        self.assertEqual(len(events), 2)


class MergeTest(unittest.TestCase):
    def test_merged_duration_includes_time_before_flag(self):
        def event(flag, end):
            return {"frame": flag, "start_frame": flag - 100, "end_frame": end, "position": (160, 180),
                    "timestamp": "", "seconds": flag / FPS, "still_duration_sec": (end - flag + 100) / FPS,
                    "best_area": 0, "capture_path": ""}

        merged = detector.merge_nearby_events(
            [event(100, 150), event(260, 300)], FPS, distance_threshold_px=10, gap_seconds_threshold=15,
        )
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["still_duration_sec"], 30.0)


if __name__ == "__main__":
    unittest.main()
