"""
frames/ 폴더(이미지)와 라벨 zip 압축 해제 폴더를 합쳐서
YOLO 학습용 폴더 구조로 자동 정리하는 스크립트.

사용법:
    python prepare_dataset.py --frames frames --labels labels_my-project-name --out finetune_dataset

실행 전 준비물:
    1. frames/ 폴더: ffmpeg로 뽑은 원본 사진들 (gundae_001.jpg, meongdong_001.jpg ...)
    2. 라벨 zip을 미리 압축 해제한 폴더 (같은 이름의 .txt 파일들이 들어있음)

결과:
    finetune_dataset/
    ├── images/train/  (80%)
    ├── images/val/    (20%)
    ├── labels/train/
    ├── labels/val/
    └── data.yaml
"""

import argparse
import random
import shutil
from pathlib import Path


def prepare_dataset(frames_dir: str, labels_dir: str, out_dir: str, val_ratio: float = 0.2, seed: int = 42):
    frames_dir = Path(frames_dir)
    labels_dir = Path(labels_dir)
    out_dir = Path(out_dir)

    image_exts = {".jpg", ".jpeg", ".png"}
    images = sorted([p for p in frames_dir.iterdir() if p.suffix.lower() in image_exts])

    if not images:
        raise FileNotFoundError(f"{frames_dir}에서 이미지 파일을 찾을 수 없습니다.")

    # 이미지와 짝이 맞는 라벨(.txt)이 있는지 확인
    pairs = []
    missing_labels = []
    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            pairs.append((img_path, label_path))
        else:
            missing_labels.append(img_path.name)

    if missing_labels:
        print(f"[경고] 라벨이 없는 이미지 {len(missing_labels)}개 (스킵됨): {missing_labels[:5]}{'...' if len(missing_labels) > 5 else ''}")

    print(f"[INFO] 이미지-라벨 짝 {len(pairs)}개 발견")

    random.seed(seed)
    random.shuffle(pairs)

    n_val = max(1, int(len(pairs) * val_ratio))
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    print(f"[INFO] train {len(train_pairs)}개 / val {len(val_pairs)}개로 분할")

    for split_name, split_pairs in [("train", train_pairs), ("val", val_pairs)]:
        img_out = out_dir / "images" / split_name
        lbl_out = out_dir / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        for img_path, label_path in split_pairs:
            shutil.copy(img_path, img_out / img_path.name)
            shutil.copy(label_path, lbl_out / label_path.name)

    # data.yaml 생성 (클래스는 car 하나)
    data_yaml = out_dir / "data.yaml"
    with open(data_yaml, "w", encoding="utf-8") as f:
        f.write(f"train: {(out_dir / 'images' / 'train').resolve()}\n")
        f.write(f"val: {(out_dir / 'images' / 'val').resolve()}\n")
        f.write("nc: 1\n")
        f.write("names: ['car']\n")

    print(f"\n완료! 데이터셋 폴더: {out_dir.resolve()}")
    print(f"data.yaml 생성됨: {data_yaml.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="frames + 라벨을 YOLO 학습용 폴더 구조로 정리")
    parser.add_argument("--frames", required=True, help="원본 이미지가 있는 폴더 (예: frames)")
    parser.add_argument("--labels", required=True, help="라벨 .txt 파일들이 있는 폴더 (zip 압축 해제한 폴더)")
    parser.add_argument("--out", default="finetune_dataset", help="결과 폴더 이름 (기본: finetune_dataset)")
    parser.add_argument("--val-ratio", type=float, default=0.2, help="검증용으로 뗄 비율 (기본 0.2 = 20%%)")
    args = parser.parse_args()

    prepare_dataset(args.frames, args.labels, args.out, args.val_ratio)