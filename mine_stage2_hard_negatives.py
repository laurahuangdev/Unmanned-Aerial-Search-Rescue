"""Mine Stage 2 hard negatives from Stage 1's training-image proposals.

The source images come only from the training split. Candidate crops that
intersect any ground-truth person box are excluded so saved examples are safe
background negatives for the cascade's person classifier.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
import torchvision.transforms.functional as TF

from cascade_infer import crop_with_padding, merged_candidates
from stage1_train import (
    CELL_SIZE,
    IMAGE_H,
    IMAGE_W,
    CandidateNet,
    enhance_lab_dog,
    prepare_stage1_tensor,
)
from stage2_train import Stage2Classifier


SOURCE_CROP = 96
STAGE2_INPUT = 64
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def crop_intersects_box(cx, cy, crop_w, crop_h, box):
    x1, y1, x2, y2 = box
    return (
        cx + crop_w / 2 > x1 and cx - crop_w / 2 < x2
        and cy + crop_h / 2 > y1 and cy - crop_h / 2 < y2
    )


def main():
    parser = argparse.ArgumentParser(
        description="Mine high-scoring background crops for Stage 2 training"
    )
    parser.add_argument("--data", type=Path, default=Path("data/dataset_stages"))
    parser.add_argument("--stage1", type=Path, default=Path("runs/stage1/exp01.pt"))
    parser.add_argument("--stage2", type=Path, default=Path("runs/stage2/exp01.pt"))
    parser.add_argument(
        "--out", type=Path,
        default=Path("data/mined_stage2_hard_negatives/exp01"),
    )
    parser.add_argument("--stage1-threshold", type=float, default=0.15)
    parser.add_argument("--proposal-min-distance", type=float, default=1.5)
    parser.add_argument("--max-proposals", type=int, default=50)
    parser.add_argument("--mine-threshold", type=float, default=0.10,
                        help="Keep background crops whose current person score meets this value")
    parser.add_argument("--max-per-image", type=int, default=8)
    args = parser.parse_args()
    if args.max_per_image < 1:
        parser.error("--max-per-image must be >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stage1_checkpoint = torch.load(args.stage1, map_location=device, weights_only=False)
    stage1_model = CandidateNet().to(device)
    stage1_model.load_state_dict(stage1_checkpoint["model"])
    stage1_model.eval()

    stage2_checkpoint = torch.load(args.stage2, map_location=device, weights_only=False)
    stage2_model = Stage2Classifier(
        num_classes=len(stage2_checkpoint["class_to_idx"])
    ).to(device)
    stage2_model.load_state_dict(stage2_checkpoint["model"])
    stage2_model.eval()
    person_idx = int(stage2_checkpoint["person_idx"])

    split_dir = args.data / "stage1" / "train"
    index_path = split_dir / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing Stage 1 training index: {index_path}")
    args.out.mkdir(parents=True, exist_ok=True)
    records = []
    crop_w = max(1, round(SOURCE_CROP * IMAGE_W / 1920))
    crop_h = max(1, round(SOURCE_CROP * IMAGE_H / 1080))

    with index_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    for row_number, row in enumerate(rows, start=1):
        image_path = split_dir / row["image"]
        rgb = np.asarray(Image.open(image_path).convert("RGB"))
        if rgb.shape[:2] != (IMAGE_H, IMAGE_W):
            raise ValueError(
                f"{image_path}: expected {IMAGE_W}x{IMAGE_H}, "
                f"got {rgb.shape[1]}x{rgb.shape[0]}"
            )
        gt_boxes = json.loads(row["boxes_960x540"])

        stage1_tensor = prepare_stage1_tensor(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            probability = stage1_model(stage1_tensor).sigmoid()[0, 0].cpu().numpy()
        proposals = merged_candidates(
            probability,
            args.stage1_threshold,
            min_distance=args.proposal_min_distance,
            max_candidates=args.max_proposals,
        )

        backgrounds = []
        for proposal_index, proposal in enumerate(proposals):
            grid_x, grid_y = proposal["center_grid"]
            cx = (grid_x + 0.5) * CELL_SIZE
            cy = (grid_y + 0.5) * CELL_SIZE
            # Reject any crop touching a labeled person, including partial overlaps.
            if any(crop_intersects_box(cx, cy, crop_w, crop_h, box) for box in gt_boxes):
                continue
            crop = crop_with_padding(rgb, cx, cy, crop_w, crop_h)
            crop = cv2.resize(crop, (STAGE2_INPUT, STAGE2_INPUT),
                              interpolation=cv2.INTER_LINEAR)
            enhanced = enhance_lab_dog(crop)
            backgrounds.append((proposal_index, proposal, crop, TF.to_tensor(Image.fromarray(enhanced))))

        if backgrounds:
            batch = torch.stack([item[3] for item in backgrounds]).to(device)
            with torch.no_grad():
                scores = stage2_model(batch).softmax(dim=1)[:, person_idx].cpu().numpy()
            selected = [
                (float(score), item) for score, item in zip(scores, backgrounds)
                if float(score) >= args.mine_threshold
            ]
            selected.sort(key=lambda pair: pair[0], reverse=True)
            for rank, (score, item) in enumerate(selected[:args.max_per_image]):
                proposal_index, proposal, raw_crop, _ = item
                filename = (
                    f"frame_{Path(row['image']).stem}_candidate_{proposal_index:03d}_"
                    f"p{score:.3f}.jpg"
                )
                Image.fromarray(raw_crop).save(args.out / filename, quality=95)
                records.append({
                    "file": filename,
                    "source_image": row["image"],
                    "proposal_index": proposal_index,
                    "stage1_score": f"{proposal['score']:.6f}",
                    "person_score": f"{score:.6f}",
                })

        if row_number % 100 == 0:
            print(f"processed {row_number}/{len(rows)} training images; mined={len(records)}",
                  flush=True)

    manifest = args.out / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["file", "source_image", "proposal_index", "stage1_score", "person_score"],
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"device={device}; training_images={len(rows)}; hard_negatives={len(records)}")
    print(f"mine_threshold={args.mine_threshold}; max_per_image={args.max_per_image}")
    print(f"hard_negative_dir={args.out}")
    print(f"manifest={manifest}")


if __name__ == "__main__":
    main()
