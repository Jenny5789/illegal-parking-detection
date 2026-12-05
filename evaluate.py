"""
정량 평가: ground_truth.csv(정답) vs <video>_events.csv(시스템 예측) 비교

사용법:
    python evaluate.py --gt ground_truth.csv --pred runs/stop_detection/gundae_events.csv \
        --video gundae --still-seconds 10 --tolerance 3

개념:
    - ground_truth.csv: 사람이 직접 라벨링한 "실제 정차 구간" (start_sec ~ end_sec)
    - <video>_events.csv: step3_stop_detection.py가 자동 생성한 "시스템이 플래그한 시점"
    - 정답 구간의 길이(end_sec - start_sec)가 --still-seconds 이상이면
      "이 구간은 불법주정차로 플래그되어야 정답" 으로 간주
    - 시스템이 그 구간 안(약간의 tolerance 포함)에서 플래그를 냈으면 TP (정답 1건당 감지 1건만 인정)
    - 플래그되어야 하는데 안 낸 경우 FN
    - 정답 구간과 매칭 안 되는 플래그(엉뚱한 시점/너무 짧은 정차/같은 구간의 중복 플래그)는 FP
"""

import argparse
import csv


def load_ground_truth(path: str, video: str):
    intervals = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["video"] != video:
                continue
            if not row.get("start_sec") or not row.get("end_sec"):
                continue  # 빈 템플릿 행 건너뜀
            intervals.append({
                "vehicle_desc": row.get("vehicle_desc", ""),
                "start_sec": float(row["start_sec"]),
                "end_sec": float(row["end_sec"]),
            })
    return intervals


def load_predictions(path: str):
    preds = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            preds.append({
                "track_id": row["track_id"],
                "seconds": float(row["seconds"]),
            })
    return preds


def evaluate(gt_intervals, predictions, still_seconds: float, tolerance: float):
    # 정답 구간 중 "이 길이면 실제로 플래그되어야 정답"인 것만 필터링
    qualifying = [gt for gt in gt_intervals if (gt["end_sec"] - gt["start_sec"]) >= still_seconds]

    pred_matched = [False] * len(predictions)
    tp = 0
    fn = 0
    fn_details = []

    # 정답 1건과 감지 1건만 짝지음(중복 감지는 FP). 먼저 끝나는 구간부터 가장 이른 감지를 배정하면
    # 겹치는 구간이 있어도 TP가 최대가 됨
    for gt in sorted(qualifying, key=lambda g: g["end_sec"]):
        window_start = gt["start_sec"] + still_seconds - tolerance
        window_end = gt["end_sec"] + tolerance
        candidates = [
            i for i, pred in enumerate(predictions)
            if not pred_matched[i] and window_start <= pred["seconds"] <= window_end
        ]
        if candidates:
            tp += 1
            pred_matched[min(candidates, key=lambda i: predictions[i]["seconds"])] = True
        else:
            fn += 1
            fn_details.append(gt)

    fp = sum(1 for matched in pred_matched if not matched)
    fp_details = [predictions[i] for i, matched in enumerate(pred_matched) if not matched]

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1,
        "qualifying_gt_count": len(qualifying),
        "fn_details": fn_details,
        "fp_details": fp_details,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="불법주정차 탐지 정량 평가 (Precision/Recall/F1)")
    parser.add_argument("--gt", required=True, help="ground_truth.csv 경로")
    parser.add_argument("--pred", required=True, help="<video>_events.csv 경로")
    parser.add_argument("--video", required=True, help="ground_truth.csv에서 필터링할 video 이름")
    parser.add_argument("--still-seconds", type=float, required=True,
                         help="이번 실행에서 실제로 사용한 --still-seconds 값과 반드시 동일하게 입력")
    parser.add_argument("--tolerance", type=float, default=3.0,
                         help="정답 구간과 매칭 시 허용할 오차(초, 기본 3)")
    args = parser.parse_args()

    gt_intervals = load_ground_truth(args.gt, args.video)
    predictions = load_predictions(args.pred)

    if not gt_intervals:
        print(f"[경고] ground_truth.csv에 video='{args.video}' 라벨이 없습니다. 먼저 라벨링해주세요.")
        exit(1)

    result = evaluate(gt_intervals, predictions, args.still_seconds, args.tolerance)

    print(f"video={args.video}  still_seconds={args.still_seconds}  tolerance={args.tolerance}")
    print(f"정답 구간 중 '플래그 되어야 할' 개수: {result['qualifying_gt_count']}")
    print(f"TP={result['tp']}  FP={result['fp']}  FN={result['fn']}")
    print(f"Precision={result['precision']:.3f}  Recall={result['recall']:.3f}  F1={result['f1']:.3f}")

    if result["fn_details"]:
        print("\n--- 놓친 정답 구간 (FN) ---")
        for gt in result["fn_details"]:
            print(f"  {gt['vehicle_desc']}: {gt['start_sec']}s ~ {gt['end_sec']}s")

    if result["fp_details"]:
        print("\n--- 엉뚱하게 플래그된 것 (FP) ---")
        for pred in result["fp_details"]:
            print(f"  track_id={pred['track_id']}  seconds={pred['seconds']}")