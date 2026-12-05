"""
불법주정차 탐지 핵심 모듈 (탐지 + 추적 + 정지 판단)
YOLOv8으로 차량 탐지, DeepSORT로 추적, centroid 이동거리로 정지 상태 판단.
ROI(단속구역) 내부 차량만 판단 대상으로 삼고, N초 이상 정지 지속 시 "불법 주정차"로 플래그.

CLI 실행: python detector.py --name test_video1
"""

import argparse
import csv
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent.parent
ROIS_JSON = BASE_DIR / "rois.json"

VEHICLE_CLASSES = [2, 5, 7]  # COCO: car, bus, truck (motorcycle 제외)
DEVICE = 0 if torch.cuda.is_available() else "cpu"
DEFAULT_NAME = "test_video1"


def load_roi_polygons(name: str):
    """rois.json에서 영상 이름에 해당하는 ROI 다각형 리스트 반환. 없으면 None(전체 프레임 판단)."""
    if not ROIS_JSON.exists():
        return None

    with open(ROIS_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    if name not in data:
        return None

    polygons = data[name]
    if polygons and isinstance(polygons[0][0], (int, float)):
        polygons = [polygons]  # 예전 단일 다각형 형식 하위호환
    return polygons


def roi_overlap_ratio(bbox, roi_polygons):
    """차량 박스가 ROI와 겹치는 면적 비율(0~1). roi_polygons 없으면 항상 1.0."""
    if not roi_polygons:
        return 1.0

    x1, y1, x2, y2 = bbox
    x1i, y1i, x2i, y2i = int(x1), int(y1), int(x2), int(y2)
    box_w, box_h = x2i - x1i, y2i - y1i
    if box_w <= 0 or box_h <= 0:
        return 0.0

    mask = np.zeros((box_h, box_w), dtype=np.uint8)
    for polygon in roi_polygons:
        shifted = np.array([[px - x1i, py - y1i] for px, py in polygon], dtype=np.int32)
        cv2.fillPoly(mask, [shifted], 255)

    return cv2.countNonZero(mask) / (box_w * box_h)


def format_timestamp(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m:02d}:{s:02d}"


def resolve_capture_path(value):
    """이벤트 CSV의 capture_path(프로젝트 루트 기준 상대경로)를 실제 경로로 변환. 값이 없으면 None."""
    if not isinstance(value, str) or not value:
        return None
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


def rebase_anchor(state, box):
    """정지 판단 기준(중심점·크기)을 현재 박스로 다시 잡음. 누적 정지 시간은 건드리지 않음."""
    l, t, r, b = box
    centroid = ((l + r) / 2, b)
    state["anchor_centroid"] = centroid
    state["anchor_box_diagonal"] = math.hypot(r - l, b - t)
    state["stable_area"] = (r - l) * (b - t)
    state["moved_frames"] = 0
    state["position_history"].clear()
    state["position_history"].append(centroid)


def merge_nearby_events(events, fps, distance_threshold_px, gap_seconds_threshold=5.0):
    """
    같은 차량이 리셋 등으로 여러 건으로 쪼개져 기록된 경우, 위치/시간 간격이 가까우면 하나로 병합.
    gap_seconds_threshold는 still_seconds보다 커야 함 (재축적에 최소 still_seconds가 걸리므로).
    """
    gap_frames_threshold = gap_seconds_threshold * fps
    events_sorted = sorted(events, key=lambda e: e["frame"])
    merged = []

    for ev in events_sorted:
        target = None
        for kept in merged:
            if kept.get("departed"):
                continue  # 자리를 벗어난 것이 확인된 이벤트에는 이후 차량을 합치지 않음
            gap = max(0, ev["frame"] - kept["end_frame"])
            if gap > gap_frames_threshold:
                continue
            dist = math.hypot(ev["position"][0] - kept["position"][0], ev["position"][1] - kept["position"][1])
            if dist <= distance_threshold_px:
                target = kept
                break

        if target is None:
            merged.append(dict(ev))
        else:
            # position은 최초(seed) 이벤트 값을 유지 (재연결이 여러 번 이어지며 누적 드리프트되는 것 방지)
            target["end_frame"] = max(target["end_frame"], ev["end_frame"])
            if ev["frame"] < target["frame"]:
                target["frame"] = ev["frame"]
                target["timestamp"] = ev["timestamp"]
                target["seconds"] = ev["seconds"]
                target["position"] = ev["position"]
            target["departed"] = ev.get("departed", False)
            target["start_frame"] = min(target["start_frame"], ev["start_frame"])
            if ev.get("best_area", 0) > target.get("best_area", 0):
                target["best_area"] = ev["best_area"]
                target["capture_path"] = ev["capture_path"]
            # frame은 판정(flag) 시점이므로, 정지 시간은 정지가 시작된 start_frame부터 계산
            target["still_duration_sec"] = round((target["end_frame"] - target["start_frame"]) / fps, 1)

    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv8 + DeepSORT + 정지 판단(불법 주정차 탐지)")
    parser.add_argument("--name", default=DEFAULT_NAME, help="영상 이름 (확장자 제외). data/<name>.mp4 사용")
    parser.add_argument("--model", default="yolov8s.pt", help="YOLOv8 가중치 파일")
    parser.add_argument("--imgsz", type=int, default=1280, help="YOLO 추론 해상도")
    parser.add_argument("--conf", type=float, default=0.3, help="confidence threshold")
    parser.add_argument("--max-age", type=int, default=45, help="트랙 유지 최대 프레임 수")
    parser.add_argument("--n-init", type=int, default=3, help="트랙 확정에 필요한 연속 탐지 프레임 수")
    parser.add_argument("--movement-threshold-ratio", type=float, default=0.03,
                         help="정지로 간주할 최대 이동거리 (박스 대각선 대비 비율)")
    parser.add_argument("--still-seconds", type=float, default=10.0, help="불법 주정차 판단 정지 지속시간(초)")
    parser.add_argument("--movement-tolerance-seconds", type=float, default=1.0,
                         help="이 시간 이내 순간 이동은 무시")
    parser.add_argument("--reid-grace-seconds", type=float, default=3.0,
                         help="트랙 소실 후 재연결 허용 시간(초)")
    parser.add_argument("--reid-max-distance", type=float, default=None,
                         help="ID 재연결 시 허용 거리(px). 미지정 시 해상도 기준 자동 계산")
    parser.add_argument("--roi-overlap-threshold", type=float, default=0.5,
                         help="ROI 겹침 비율 기준(0~1)")
    return parser.parse_args()


def run_stop_detection(
    video_path: Path,
    output_path: Path,
    log_path: Path,
    conf: float,
    max_age: int,
    n_init: int,
    movement_threshold_ratio: float,
    still_seconds: float,
    movement_tolerance_seconds: float = 1.0,
    reid_grace_seconds: float = 3.0,
    reid_max_distance: float = None,
    roi_polygons=None,
    roi_overlap_threshold: float = 0.5,
    model_name: str = "yolov8s.pt",
    imgsz: int = 1280,
    progress_callback=None,
    progress_every: int = 5,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # 이전 실행의 캡처 잔재 제거 (트랙 ID는 실행마다 새로 매겨져 파일명이 겹치지 않고 계속 쌓임)
    captures_dir = output_path.parent / f"{video_path.stem}_captures"
    if captures_dir.exists():
        import shutil
        shutil.rmtree(captures_dir)
    captures_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] 사용 device: {DEVICE}")
    model = YOLO(model_name)
    tracker = DeepSort(max_age=max_age, n_init=n_init, max_iou_distance=0.8)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    still_frames_limit = int(still_seconds * fps)
    movement_tolerance_frames = max(1, int(movement_tolerance_seconds * fps))
    reid_grace_frames = max(1, int(reid_grace_seconds * fps))
    SMOOTH_WINDOW_FRAMES = max(1, round(1.5 * fps))  # 좌표 노이즈 제거용 중간값 윈도우

    if reid_max_distance is None:
        reid_max_distance = width * 0.08

    box_thickness = max(2, round(width / 480))
    font_scale = max(0.6, width / 2000)
    font_thickness = max(2, round(font_scale * 2))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(
            f"영상 writer를 열 수 없습니다: {output_path}\n"
            "(코덱 'mp4v' 문제일 수 있습니다. fourcc를 'XVID'+.avi로 시도해보세요.)"
        )

    track_state = {}
    flagged_events = []

    def finalize_flagged_event(track_id, state, end_frame_idx, departed=False):
        """정지 이벤트 확정 시 최종 정차시간 계산 후 기록."""
        event_time = format_timestamp(state["flag_frame_idx"] / fps)
        final_duration = round(state["still_frames"] / fps, 1)
        flagged_events.append({
            "track_id": track_id,
            "frame": state["flag_frame_idx"],
            "start_frame": state["flag_frame_idx"] - state["flag_still_frames"],
            "end_frame": end_frame_idx,
            "departed": departed,
            "position": state["anchor_centroid"],
            "timestamp": event_time,
            "seconds": round(state["flag_frame_idx"] / fps, 1),
            "still_duration_sec": final_duration,
            "best_area": state["best_area"],
            "capture_path": state["best_capture_path"],
        })
        print(f"[불법 주정차 최종 기록] {event_time} - 차량 ID {track_id} - "
              f"총 {final_duration}초간 정지 (캡처: {state['best_capture_path']})")

    frame_idx = 0
    last_valid_frame = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model.predict(
            source=frame, classes=VEHICLE_CLASSES, conf=conf, device=DEVICE, imgsz=imgsz, verbose=False,
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(([x1, y1, x2 - x1, y2 - y1], float(box.conf[0]), int(box.cls[0])))

        tracks = tracker.update_tracks(detections, frame=frame)
        clean_frame = frame.copy()  # 캡처는 항상 이 원본에서 잘라내어 다른 트랙 라벨 텍스트 누출 방지

        for track in tracks:
            if not track.is_confirmed():
                continue
            if track.time_since_update > 0:
                continue  # 칼만 필터 예측만 된 프레임은 판정 대상에서 제외

            track_id = track.track_id
            l, t, r, b = track.to_ltrb()
            # 중심점: 좌우는 박스 중앙, 상하는 바닥선(b). 지붕은 그림자/조명에 흔들리기 쉬움
            cx = (l + r) / 2
            cy = b
            overlap = roi_overlap_ratio((l, t, r, b), roi_polygons)

            if overlap < roi_overlap_threshold:
                state = track_state.get(track_id)
                if state is not None:
                    state["last_seen_frame"] = frame_idx
                    # 가림으로 박스가 일그러진 경우가 아니라 실제로 ROI를 벗어난 상태가 지속되면 이벤트 종료
                    if (r - l) * (b - t) >= 0.6 * state["stable_area"]:
                        state["outside_frames"] += 1
                        if state["outside_frames"] >= movement_tolerance_frames:
                            if state["flagged"]:
                                anchor_cx, anchor_cy = state["anchor_centroid"]
                                departed = math.hypot((l + r) / 2 - anchor_cx, b - anchor_cy) > reid_max_distance
                                finalize_flagged_event(
                                    track_id, state, frame_idx - state["outside_frames"] + 1, departed=departed,
                                )
                            del track_state[track_id]
                cv2.rectangle(frame, (int(l), int(t)), (int(r), int(b)), (180, 180, 180), max(1, box_thickness - 2))
                cv2.putText(frame, f"ID {track_id}", (int(l), int(t) - int(10 * font_scale)),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (180, 180, 180), max(1, font_thickness - 1))
                continue

            if track_id not in track_state:
                # 최근 소실된 트랙 중 위치/크기가 비슷한 게 있으면 상태를 이어받음 (오클루전으로 인한 ID 교체 대응)
                adopted_from = None
                best_dist = None
                current_box_area = (r - l) * (b - t)
                for old_id, old_state in track_state.items():
                    frames_since_seen = frame_idx - old_state["last_seen_frame"]
                    if frames_since_seen <= 0 or frames_since_seen > reid_grace_frames:
                        continue
                    if old_state["still_frames"] == 0:
                        continue  # 이동 중이던 트랙은 재연결 후보에서 제외
                    old_cx, old_cy = old_state["anchor_centroid"]
                    dist = math.hypot(cx - old_cx, cy - old_cy)
                    if dist > reid_max_distance:
                        continue
                    old_area = old_state.get("stable_area", 0)
                    if old_area > 0:
                        area_ratio = current_box_area / old_area
                        if area_ratio < 0.5 or area_ratio > 2.0:
                            continue  # 위치는 가까워도 크기가 크게 다르면 다른 차량으로 판단
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        adopted_from = old_id

                if adopted_from is not None:
                    inherited = track_state.pop(adopted_from)
                    gap_frames = frame_idx - inherited["last_seen_frame"]
                    inherited["still_frames"] += gap_frames
                    inherited["anchor_centroid"] = (cx, cy)
                    inherited["anchor_box_diagonal"] = math.hypot(r - l, b - t)
                    inherited["stable_area"] = (r - l) * (b - t)
                    inherited["moved_frames"] = 0
                    inherited["last_seen_frame"] = frame_idx
                    inherited["last_judged_frame"] = frame_idx
                    inherited["occluded_since"] = None
                    inherited["rebased"] = False
                    inherited["outside_frames"] = 0
                    inherited["position_history"] = deque([(cx, cy)], maxlen=SMOOTH_WINDOW_FRAMES)
                    track_state[track_id] = inherited
                    print(f"[INFO] ID {track_id} <- ID {adopted_from} 상태 계승 "
                          f"(거리={best_dist:.1f}px, 가려진 프레임 {gap_frames}개, "
                          f"정지 프레임={inherited['still_frames']})")
                else:
                    track_state[track_id] = {
                        "anchor_centroid": (cx, cy),
                        "anchor_box_diagonal": math.hypot(r - l, b - t),
                        "stable_area": (r - l) * (b - t),
                        "still_frames": 0,
                        "moved_frames": 0,
                        "flagged": False,
                        "flag_frame_idx": None,
                        "flag_still_frames": 0,
                        "last_seen_frame": frame_idx,
                        "last_judged_frame": frame_idx,
                        "occluded_since": None,
                        "rebased": False,
                        "full_area": 0.0,
                        "outside_frames": 0,
                        "best_area": 0.0,
                        "best_capture_path": "",
                        "position_history": deque([(cx, cy)], maxlen=SMOOTH_WINDOW_FRAMES),
                    }
            else:
                state = track_state[track_id]
                state["last_seen_frame"] = frame_idx
                state["outside_frames"] = 0

                # 부분 가림 감지: 박스 면적이 급감하면 사람/다른 차량에 가려진 것으로 보고 이번 프레임 판정 제외
                current_area = (r - l) * (b - t)
                current_diagonal = math.hypot(r - l, b - t)
                rebase_needed = False
                if current_area < 0.6 * state["stable_area"]:
                    if state["occluded_since"] is None:
                        state["occluded_since"] = frame_idx
                    if frame_idx - state["occluded_since"] < reid_grace_frames:
                        continue
                    # 작아진 상태가 유예시간 넘게 지속되면 새 크기를 기준으로 판정 재개
                    if not state["rebased"]:
                        state["full_area"] = state["stable_area"]
                        state["rebased"] = True
                    rebase_needed = True
                elif state["rebased"]:
                    # 오래 가려졌던 차가 원래 크기로 돌아오는 중이면 크기 변화를 이동으로 보지 않음
                    if current_area >= 0.8 * state["full_area"]:
                        state["rebased"] = False
                        rebase_needed = True
                    elif current_diagonal > 1.3 * state["anchor_box_diagonal"]:
                        rebase_needed = True
                state["occluded_since"] = None

                # 가림으로 판정에서 빠졌던 프레임도, 여전히 정지 상태면 정지 시간에 포함
                skipped_frames = max(0, frame_idx - state["last_judged_frame"] - 1)
                state["last_judged_frame"] = frame_idx

                if rebase_needed:
                    anchor_cx, anchor_cy = state["anchor_centroid"]
                    if math.hypot(cx - anchor_cx, cy - anchor_cy) > reid_max_distance:
                        if state["flagged"]:
                            finalize_flagged_event(track_id, state, frame_idx)
                        state["still_frames"] = 0
                        state["flagged"] = False
                        skipped_frames = 0
                    rebase_anchor(state, (l, t, r, b))
                state["stable_area"] = current_area

                # 좌표 노이즈 제거용 중간값 스무딩
                state["position_history"].append((cx, cy))
                hist_xs = sorted(p[0] for p in state["position_history"])
                hist_ys = sorted(p[1] for p in state["position_history"])
                mid = len(hist_xs) // 2
                smoothed_cx = hist_xs[mid]
                smoothed_cy = hist_ys[mid]

                anchor_cx, anchor_cy = state["anchor_centroid"]
                distance = math.hypot(smoothed_cx - anchor_cx, smoothed_cy - anchor_cy)

                # 정면으로 다가오거나 멀어지는 차량은 위치는 그대로고 크기만 변함 -> 크기 변화도 이동 판정에 반영
                size_ratio = current_diagonal / state["anchor_box_diagonal"]
                size_changed_significantly = abs(size_ratio - 1.0) > 0.3

                # 이동거리 허용치: 박스 크기 대비 비율(원근 보정) + 상하한선(px)
                MAX_MOVEMENT_THRESHOLD_PX = 30.0
                MIN_MOVEMENT_THRESHOLD_PX = 15.0
                raw_threshold = movement_threshold_ratio * state["anchor_box_diagonal"]
                effective_threshold_px = max(MIN_MOVEMENT_THRESHOLD_PX, min(raw_threshold, MAX_MOVEMENT_THRESHOLD_PX))

                if distance <= effective_threshold_px and not size_changed_significantly:
                    # 정지 유지. anchor는 2%씩만 현재 위치로 따라가게 해서 극저속 드리프트는 흡수하되
                    # 실제 이동은 여전히 감지되도록 함
                    state["still_frames"] += 1 + skipped_frames
                    state["moved_frames"] = max(0, state["moved_frames"] - 1)

                    ANCHOR_FOLLOW_RATIO = 0.02
                    state["anchor_centroid"] = (
                        anchor_cx + ANCHOR_FOLLOW_RATIO * (smoothed_cx - anchor_cx),
                        anchor_cy + ANCHOR_FOLLOW_RATIO * (smoothed_cy - anchor_cy),
                    )
                else:
                    # 기준점 이탈. 순간적인 튐은 movement_tolerance_frames 동안 유예
                    state["moved_frames"] += 1
                    if state["moved_frames"] >= movement_tolerance_frames:
                        print(f"[RESET] ID {track_id}: still_frames={state['still_frames']} -> 0, "
                              f"distance={distance:.1f}px, threshold={effective_threshold_px:.1f}px, frame={frame_idx}")
                        if state["flagged"]:
                            finalize_flagged_event(track_id, state, frame_idx)
                        state["still_frames"] = 0
                        state["flagged"] = False
                        state["flag_frame_idx"] = None
                        state["anchor_centroid"] = (cx, cy)
                        state["anchor_box_diagonal"] = math.hypot(r - l, b - t)
                        state["moved_frames"] = 0

            # 지금까지 본 프레임 중 가장 큰(잘 보이는) 박스를 캡처로 저장
            CAPTURE_SIZE = (300, 200)
            box_area = (r - l) * (b - t)
            state_for_capture = track_state[track_id]
            if box_area > state_for_capture["best_area"]:
                x1c, y1c = max(0, int(l)), max(0, int(t))
                x2c, y2c = min(clean_frame.shape[1], int(r)), min(clean_frame.shape[0], int(b))
                if x2c > x1c and y2c > y1c:
                    best_path = captures_dir / f"track{track_id}_best.jpg"
                    crop_resized = cv2.resize(clean_frame[y1c:y2c, x1c:x2c], CAPTURE_SIZE)
                    cv2.imwrite(str(best_path), crop_resized)
                    state_for_capture["best_area"] = box_area
                    state_for_capture["best_capture_path"] = str(best_path.relative_to(BASE_DIR))

            still_frames = track_state[track_id]["still_frames"]
            is_illegal = still_frames >= still_frames_limit

            if is_illegal and not track_state[track_id]["flagged"]:
                track_state[track_id]["flagged"] = True
                track_state[track_id]["flag_frame_idx"] = frame_idx
                track_state[track_id]["flag_still_frames"] = still_frames
                print(f"[불법 주정차 감지 시작] {format_timestamp(frame_idx / fps)} - 차량 ID {track_id}")

            if is_illegal:
                color, label = (0, 0, 255), f"ID {track_id} STOPPED {round(still_frames / fps, 1)}s"
            elif still_frames > 0:
                color, label = (0, 165, 255), f"ID {track_id} still {round(still_frames / fps, 1)}s"
            else:
                color, label = (0, 255, 0), f"ID {track_id} MOVING"

            cv2.rectangle(frame, (int(l), int(t)), (int(r), int(b)), color, box_thickness)
            cv2.putText(frame, label, (int(l), int(t) - int(14 * font_scale)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, font_thickness)

        cv2.putText(frame, format_timestamp(frame_idx / fps),
                    (int(10 * font_scale), int(40 * font_scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 1.1, (255, 255, 255), font_thickness)

        if progress_callback is not None and frame_idx % progress_every == 0:
            progress_callback(frame_idx, total_frames, frame)

        last_valid_frame = frame
        writer.write(frame)
        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"{frame_idx} 프레임 처리 중...")

    cap.release()
    writer.release()

    for track_id, state in track_state.items():
        if state["flagged"]:
            # 도중에 사라진 차량은 영상 끝이 아니라 마지막으로 보인 시점에 이벤트 종료
            finalize_flagged_event(track_id, state, state["last_seen_frame"] + 1)

    if progress_callback is not None:
        progress_callback(frame_idx, total_frames, last_valid_frame)

    flagged_events.sort(key=lambda e: e["frame"])

    # 바로 옆에 붙어 주차된 다른 차량까지 합치지 않도록 병합 거리는 엄격하게(해상도의 2%)
    merge_max_distance = width * 0.02
    before_count = len(flagged_events)
    flagged_events = merge_nearby_events(
        flagged_events, fps, merge_max_distance,
        gap_seconds_threshold=still_seconds + 5.0,
    )
    if len(flagged_events) < before_count:
        print(f"[INFO] 이벤트 병합: {before_count}건 -> {len(flagged_events)}건")

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(
            f, fieldnames=["track_id", "frame", "timestamp", "seconds", "still_duration_sec", "capture_path"],
            extrasaction="ignore",
        )
        writer_csv.writeheader()
        writer_csv.writerows(flagged_events)

    print(f"\n완료: {output_path}")
    print(f"로그 저장: {log_path}")
    print(f"불법 주정차 감지 건수: {len(flagged_events)}")


if __name__ == "__main__":
    args = parse_args()

    video_path = BASE_DIR / "data" / f"{args.name}.mp4"
    output_path = BASE_DIR / "runs" / "stop_detection" / f"{args.name}_flagged.mp4"
    log_path = BASE_DIR / "runs" / "stop_detection" / f"{args.name}_events.csv"

    if not video_path.exists():
        raise FileNotFoundError(f"영상이 없습니다: {video_path}")

    roi_polygons = load_roi_polygons(args.name)

    run_stop_detection(
        video_path, output_path, log_path,
        args.conf, args.max_age, args.n_init,
        args.movement_threshold_ratio, args.still_seconds,
        movement_tolerance_seconds=args.movement_tolerance_seconds,
        reid_grace_seconds=args.reid_grace_seconds,
        reid_max_distance=args.reid_max_distance,
        roi_overlap_threshold=args.roi_overlap_threshold,
        roi_polygons=roi_polygons,
        model_name=args.model,
        imgsz=args.imgsz,
    )