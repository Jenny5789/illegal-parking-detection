"""
YOLOv8 파인튜닝 미니 실험
- pretrained yolov8s.pt에서 이어서, 우리 CCTV 프레임 51장으로 추가 학습

사용법:
    python finetune.py --data finetune_dataset/data.yaml --epochs 30
"""

import argparse

from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLOv8 파인튜닝 미니 실험")
    parser.add_argument("--data", default="finetune_dataset/data.yaml", help="data.yaml 경로")
    parser.add_argument("--model", default="yolov8s.pt", help="시작할 pretrained 가중치")
    parser.add_argument("--epochs", type=int, default=30, help="학습 반복 횟수 (기본 30, 데이터가 적어서 이 정도면 충분)")
    parser.add_argument("--imgsz", type=int, default=1280, help="학습 이미지 해상도")
    parser.add_argument("--name", default="finetune_mini_exp", help="결과 저장 폴더 이름 (runs/detect/<name>)")
    args = parser.parse_args()

    model = YOLO(args.model)

    print(f"[INFO] {args.model} 에서 이어서 파인튜닝 시작 (epochs={args.epochs}, imgsz={args.imgsz})")

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        name=args.name,
        patience=10,  # 10 epoch 동안 개선 없으면 조기 종료 (데이터 적어서 과적합 방지)
    )

    print("\n학습 완료!")
    print(f"결과 폴더: runs/detect/{args.name}")
    print("주요 확인 파일:")
    print(f"  - runs/detect/{args.name}/weights/best.pt   (파인튜닝된 최종 가중치)")
    print(f"  - runs/detect/{args.name}/results.png        (학습 곡선 그래프)")
    print(f"  - runs/detect/{args.name}/confusion_matrix.png")