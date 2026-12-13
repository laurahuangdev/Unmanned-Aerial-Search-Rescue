"""Compare Stage 1 checkpoints on the fixed training validation split.

Reports heatmap cell recall, GT-center coverage by actual Stage 2-sized crops,
and proposal count. This is for checkpoint selection without using the test set.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from cascade_infer import merged_candidates
from stage1_train import CELL_SIZE, CandidateNet, Stage1Dataset


# A 96x96 crop at the original 1920x1080 resolution is 48x48 at Stage 1's
# 960x540 resolution.
CROP_W = CROP_H = 48


def maximum_one_to_one_matches(candidate_centers, boxes):
    """Count GT centers covered by candidate crops, matching one-to-one."""
    gt_centers = [
        ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        for box in boxes
    ]
    adjacency = []
    for pred_x, pred_y in candidate_centers:
        nearby = []
        for gt_index, (gt_x, gt_y) in enumerate(gt_centers):
            dx, dy = pred_x - gt_x, pred_y - gt_y
            if abs(dx) <= CROP_W / 2 and abs(dy) <= CROP_H / 2:
                nearby.append((dx * dx + dy * dy, gt_index))
        adjacency.append([gt_index for _, gt_index in sorted(nearby)])

    gt_to_candidate = [-1] * len(boxes)

    def assign(candidate_index, seen_gt):
        for gt_index in adjacency[candidate_index]:
            if seen_gt[gt_index]:
                continue
            seen_gt[gt_index] = True
            previous = gt_to_candidate[gt_index]
            if previous == -1 or assign(previous, seen_gt):
                gt_to_candidate[gt_index] = candidate_index
                return True
        return False

    matches = 0
    for candidate_index in range(len(candidate_centers)):
        if assign(candidate_index, [False] * len(boxes)):
            matches += 1
    return matches


def load_gt_boxes(index_csv: Path):
    boxes_by_stem = {}
    with index_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            boxes_by_stem[Path(row["image"]).stem] = json.loads(row["boxes_960x540"])
    return boxes_by_stem


@torch.no_grad()
def evaluate_checkpoint(checkpoint_path, dataset, val_indices, boxes_by_stem,
                        device, threshold, min_distance, max_proposals):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = CandidateNet().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    total_cells = total_cell_hits = total_gt = total_covered = total_proposals = 0
    per_image = []
    for count, index in enumerate(val_indices, start=1):
        image_tensor, target = dataset[index]
        probability = model(image_tensor.unsqueeze(0).to(device)).sigmoid()[0, 0].cpu().numpy()
        target_grid = target[0].numpy().astype(bool)
        predicted_grid = probability >= threshold
        total_cells += int(target_grid.sum())
        total_cell_hits += int((target_grid & predicted_grid).sum())

        image_path = dataset.images[index]
        boxes = boxes_by_stem.get(image_path.stem)
        if boxes is None:
            raise KeyError(f"No GT boxes in index.csv for {image_path.name}")
        proposals = merged_candidates(
            probability,
            threshold,
            min_distance=min_distance,
            max_candidates=max_proposals,
        )
        centers = [
            ((proposal["center_grid"][0] + 0.5) * CELL_SIZE,
             (proposal["center_grid"][1] + 0.5) * CELL_SIZE)
            for proposal in proposals
        ]
        covered = maximum_one_to_one_matches(centers, boxes)
        total_gt += len(boxes)
        total_covered += covered
        total_proposals += len(proposals)
        per_image.append({
            "checkpoint": str(checkpoint_path),
            "image": image_path.name,
            "gt_people": len(boxes),
            "proposals": len(proposals),
            "stage1_covered_gt": covered,
        })
        if count % 50 == 0:
            print(f"{checkpoint_path.name}: processed {count}/{len(val_indices)} validation images",
                  flush=True)

    image_count = len(val_indices)
    return {
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch", "unknown"),
        "images": image_count,
        "gt": total_gt,
        "cell_recall": total_cell_hits / max(1, total_cells),
        "covered_gt": total_covered,
        "gt_coverage_recall": total_covered / max(1, total_gt),
        "avg_proposals": total_proposals / max(1, image_count),
        "per_image": per_image,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare Stage 1 checkpoints on the fixed train validation split"
    )
    parser.add_argument("--data", type=Path, default=Path("data/dataset_stages"))
    parser.add_argument("--stage1", type=Path, action="append", required=True,
                        help="Stage 1 checkpoint; pass this option once per checkpoint")
    parser.add_argument("--out", type=Path,
                        default=Path("runs/improvements/stage1_val_candidates.csv"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--proposal-min-distance", type=float, default=1.0)
    parser.add_argument("--max-proposals", type=int, default=75)
    args = parser.parse_args()

    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio must be between 0 and 1")
    if args.max_proposals < 1:
        parser.error("--max-proposals must be at least 1")

    dataset = Stage1Dataset(args.data, "train", augment=False)
    indices = list(range(len(dataset)))
    random.Random(args.seed).shuffle(indices)
    val_count = max(1, round(len(indices) * args.val_ratio))
    val_indices = indices[:val_count]
    boxes_by_stem = load_gt_boxes(args.data / "stage1" / "train" / "index.csv")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}; validation_images={len(val_indices)}; seed={args.seed}; "
          f"threshold={args.threshold}; min_distance={args.proposal_min_distance}; "
          f"max_proposals={args.max_proposals}", flush=True)

    all_rows = []
    for checkpoint_path in args.stage1:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Stage 1 checkpoint not found: {checkpoint_path}")
        result = evaluate_checkpoint(
            checkpoint_path, dataset, val_indices, boxes_by_stem, device,
            args.threshold, args.proposal_min_distance, args.max_proposals,
        )
        all_rows.extend(result.pop("per_image"))
        print(
            f"{result['checkpoint']}: epoch={result['epoch']} "
            f"val_cell_recall@{args.threshold:.2f}={result['cell_recall']:.4f} "
            f"stage1_gt_coverage={result['covered_gt']}/{result['gt']} "
            f"stage1_gt_coverage_recall={result['gt_coverage_recall']:.4f} "
            f"avg_proposals={result['avg_proposals']:.2f}",
            flush=True,
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["checkpoint", "image", "gt_people", "proposals", "stage1_covered_gt"]
        )
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"per_image_results={args.out}")


if __name__ == "__main__":
    main()
