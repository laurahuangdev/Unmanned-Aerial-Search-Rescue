"""Overlay Stage 1 test ground-truth boxes on cascade inference result images."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2


def main():
    parser = argparse.ArgumentParser(
        description="Draw GT person boxes and centers over cascade result images"
    )
    parser.add_argument(
        "--index", type=Path,
        default=Path("data/dataset_stages/stage1/test/index.csv"),
    )
    parser.add_argument(
        "--results-dir", type=Path,
        default=Path("runs/exp01/debug_aligned"),
        help="Folder containing result_XXXXXX.jpg from cascade_infer.py",
    )
    parser.add_argument(
        "--out-dir", type=Path,
        default=Path("runs/exp01/debug_aligned/gt_overlay"),
    )
    args = parser.parse_args()

    if not args.index.is_file():
        raise FileNotFoundError(f"Missing index CSV: {args.index}")

    ground_truth = {}
    with args.index.open("r", encoding="utf-8-sig", newline="") as csv_file:
        for row in csv.DictReader(csv_file):
            image_id = Path(row["image"]).stem
            ground_truth[image_id] = json.loads(row["boxes_960x540"])

    result_images = sorted(args.results_dir.glob("result_*.jpg"))
    if not result_images:
        raise FileNotFoundError(f"No result_*.jpg images in {args.results_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for result_path in result_images:
        image_id = result_path.stem.removeprefix("result_")
        if image_id not in ground_truth:
            print(f"skip {result_path.name}: no matching row in index.csv")
            continue

        image = cv2.imread(str(result_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"skip {result_path.name}: could not read image")
            continue

        height, width = image.shape[:2]
        scale_x, scale_y = width / 960.0, height / 540.0
        boxes = ground_truth[image_id]

        if not boxes:
            cv2.putText(
                image, "GROUND TRUTH: no people", (18, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 0, 255), 2, cv2.LINE_AA,
            )

        for index, (x1, y1, x2, y2) in enumerate(boxes, start=1):
            left = max(0, min(width - 1, int(round(x1 * scale_x))))
            top = max(0, min(height - 1, int(round(y1 * scale_y))))
            right = max(0, min(width - 1, int(round(x2 * scale_x))))
            bottom = max(0, min(height - 1, int(round(y2 * scale_y))))
            center = ((left + right) // 2, (top + bottom) // 2)

            # Magenta rectangle and cyan center dot mark a ground-truth person.
            cv2.rectangle(image, (left, top), (right, bottom), (255, 0, 255), 2)
            cv2.circle(image, center, 5, (255, 255, 0), -1, cv2.LINE_AA)
            label_y = max(20, top - 7)
            cv2.putText(
                image, f"GT {index}", (left, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 0, 255), 2, cv2.LINE_AA,
            )

        output_path = args.out_dir / f"gt_overlay_{image_id}.jpg"
        if not cv2.imwrite(str(output_path), image):
            raise OSError(f"Could not write {output_path}")
        print(f"saved {output_path}; gt_people={len(boxes)}")

    print("Colors: magenta box/cyan dot=ground truth; yellow=Stage 1 proposal; green=Stage 2 person")


if __name__ == "__main__":
    main()
