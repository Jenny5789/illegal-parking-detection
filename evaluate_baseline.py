"""
파인튜닝 전(pretrained yolov8s.pt) 모델을, 파인튜닝에 썼던 것과 같은 val 이미지 10장으로 평가.
finetune.py 실행 후 나온 점수(파인튜닝 후)와 비교하기 위한 "Before" 기준선을 만드는 스크립트.

사용법:
    python evaluate_baseline.py --data finetune_dataset/data.yaml

주의: single_cls=True를 반드시 써야 함.
    pretrained yolov8s.pt는 car 말고도 80종류 물체를 아는 모델이라 클래스 번호가
    우리 데이터(car=0번)와 다름. single_cls=True는 "클래스가 뭐든 상관없이
    박스 위치만 맞았는지"만 보고 채점하게 해서, 파인튜닝 후 모델과 공정하게 비교 가능하게 함.
"""

import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="파인튜닝 전 모델 baseline 평가")
    parser.add_argument("--data", default="finetune_dataset/data.yaml", help="data.yaml 경로")
    parser.add_argument("--model", default="yolov8s.pt", help="평가할 (파인튜닝 안 된) 원본 모델")
    parser.add_argument("--imgsz", type=int, default=1280, help="finetune.py 때와 동일하게 맞출 것")
    parser.add_argument(
        "--project", default="runs/detect",
        help="결과를 저장할 상위 폴더 (기본: 현재 작업 폴더 기준 runs/detect)",
    )
    args = parser.parse_args()

    model = YOLO(args.model)

    print(f"[INFO] {args.model} (파인튜닝 전) 을 val셋으로 평가 (single_cls=True)")

    metrics = model.val(data=args.data, imgsz=args.imgsz, single_cls=True, project=args.project, name="baseline_eval")

    print("\n=== 파인튜닝 전(Before) 결과 ===")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall:    {metrics.box.mr:.3f}")
    print(f"mAP50:     {metrics.box.map50:.3f}")
    print(f"mAP50-95:  {metrics.box.map:.3f}")