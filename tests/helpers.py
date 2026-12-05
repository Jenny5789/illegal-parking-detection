"""
가상 테스트 도구: YOLO / DeepSORT 대신 "프레임별 박스 좌표 대본"을 넣어
detector.run_stop_detection()의 정지 판단 로직만 실행한다. 모델·영상 데이터 불필요.
"""

import contextlib
import csv
import io
import sys
import tempfile
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import detector  # noqa: E402

FPS = 10
WIDTH, HEIGHT = 640, 360


class _Track:
    time_since_update = 0

    def __init__(self, track_id, box):
        self.track_id = track_id
        self._box = box

    def is_confirmed(self):
        return True

    def to_ltrb(self):
        return self._box


class _Model:
    def __init__(self, *args, **kwargs):
        pass

    def predict(self, **kwargs):
        return [type("Result", (), {"boxes": []})()]


def run_scenario(n_frames, script, roi_polygons=None, still_seconds=10.0):
    """script(frame_idx) -> {track_id: (l, t, r, b)}. 반환값: 이벤트 CSV의 행 목록."""

    class _Tracker:
        def __init__(self, *args, **kwargs):
            self.frame_idx = 0

        def update_tracks(self, detections, frame=None):
            tracks = [_Track(i, box) for i, box in script(self.frame_idx).items()]
            self.frame_idx += 1
            return tracks

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        video = root / "virtual.avi"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (WIDTH, HEIGHT))
        for _ in range(n_frames):
            writer.write(np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8))
        writer.release()

        log_path = root / "events.csv"
        with mock.patch.object(detector, "BASE_DIR", root), \
             mock.patch.object(detector, "YOLO", _Model), \
             mock.patch.object(detector, "DeepSort", _Tracker), \
             contextlib.redirect_stdout(io.StringIO()):
            detector.run_stop_detection(
                video, root / "out" / "virtual.mp4", log_path,
                conf=0.3, max_age=60, n_init=3,
                movement_threshold_ratio=0.03, still_seconds=still_seconds,
                reid_grace_seconds=3.0, roi_polygons=roi_polygons,
            )

        with open(log_path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))
