"""Batch-evaluate the UASR cascade using original-resolution test images.

Run from the UASR project root and pass sar_test_raw.zip with --raw-zip.
Stage 1 receives a resized 960x540 frame; Stage 2 receives a 96x96 crop from
the original frame. A hit means that a positive crop contains a GT box center.
Matching is one-to-one; the detector does not predict tight person boxes.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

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


STAGE2_CROP_SOURCE = 96
STAGE2_INPUT = 64


def maximum_one_to_one_matches(predicted_centers, gt_boxes, crop_w, crop_h):
    """Match crop centers to GT boxes whose centers fall inside each crop."""
    gt_centers = [
        ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
        for box in gt_boxes
    ]
    half_w, half_h = crop_w / 2.0, crop_h / 2.0

    # Candidate-to-GT edges: the actual Stage 2 crop would cover this GT center.
    adjacency = []
    for pred_x, pred_y in predicted_centers:
        nearby = []
        for gt_index, (gt_x, gt_y) in enumerate(gt_centers):
            dx, dy = pred_x - gt_x, pred_y - gt_y
            if abs(dx) <= half_w and abs(dy) <= half_h:
                nearby.append((dx * dx + dy * dy, gt_index))
        adjacency.append([gt_index for _, gt_index in sorted(nearby)])

    gt_to_prediction = [-1] * len(gt_boxes)

    def assign(prediction_index, seen_gt):
        for gt_index in adjacency[prediction_index]:
            if seen_gt[gt_index]:
                continue
            seen_gt[gt_index] = True
            previous_prediction = gt_to_prediction[gt_index]
            if previous_prediction == -1 or assign(previous_prediction, seen_gt):
                gt_to_prediction[gt_index] = prediction_index
                return True
        return False

    matches = 0
    for prediction_index in range(len(predicted_centers)):
        if assign(prediction_index, [False] * len(gt_boxes)):
            matches += 1
    return matches


def agl_bucket(agl):
    if agl <= 40:
        return "agl_le_40m"
    if agl <= 80:
        return "agl_40_to_80m"
    return "agl_gt_80m"


def evaluate_image(rgb, gt_boxes_960, stage1_model, stage2_model,
                   person_idx, device, stage1_threshold, person_threshold,
                   proposal_min_distance, max_proposals):
    original_h, original_w = rgb.shape[:2]
    if (original_h, original_w) == (IMAGE_H, IMAGE_W):
        stage1_rgb = rgb
    else:
        stage1_rgb = cv2.resize(
            rgb, (IMAGE_W, IMAGE_H), interpolation=cv2.INTER_AREA
        )

    # index.csv boxes are in 960x540 coordinates; scale them to the input image.
    scale_x, scale_y = original_w / IMAGE_W, original_h / IMAGE_H
    gt_boxes = [
        (x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y)
        for x1, y1, x2, y2 in gt_boxes_960
    ]

    stage1_tensor = prepare_stage1_tensor(stage1_rgb).unsqueeze(0).to(device)
    with torch.no_grad():
        probability = stage1_model(stage1_tensor).sigmoid()[0, 0].cpu().numpy()
    proposals = merged_candidates(
        probability,
        stage1_threshold,
        min_distance=proposal_min_distance,
        max_candidates=max_proposals,
    )

    crop_w = max(1, int(round(STAGE2_CROP_SOURCE * original_w / 1920)))
    crop_h = max(1, int(round(STAGE2_CROP_SOURCE * original_h / 1080)))
    centers = []
    crop_tensors = []
    for proposal in proposals:
        grid_x, grid_y = proposal["center_grid"]
        center_x = (grid_x + 0.5) * CELL_SIZE * scale_x
        center_y = (grid_y + 0.5) * CELL_SIZE * scale_y
        crop = crop_with_padding(rgb, center_x, center_y, crop_w, crop_h)
        crop = cv2.resize(crop, (STAGE2_INPUT, STAGE2_INPUT),
                           interpolation=cv2.INTER_LINEAR)
        crop = enhance_lab_dog(crop)
        crop_tensor = TF.to_tensor(Image.fromarray(crop))
        centers.append((center_x, center_y))
        crop_tensors.append(crop_tensor)

    predicted_centers = []
    stage1_covered_gt = maximum_one_to_one_matches(centers, gt_boxes, crop_w, crop_h)
    if crop_tensors:
        batch = torch.stack(crop_tensors).to(device)
        with torch.no_grad():
            person_scores = stage2_model(batch).softmax(dim=1)[:, person_idx]
        selected = person_scores >= person_threshold
        predicted_centers = [
            center for center, keep in zip(centers, selected.cpu().tolist()) if keep
        ]

    tp = maximum_one_to_one_matches(predicted_centers, gt_boxes, crop_w, crop_h)
    fp = len(predicted_centers) - tp
    fn = len(gt_boxes) - tp
    return len(proposals), len(predicted_centers), tp, fp, fn, stage1_covered_gt


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate cascade detections on original-resolution test images"
    )
    parser.add_argument("--data", type=Path, default=Path("data/dataset_stages"))
    parser.add_argument(
        "--raw-zip", type=Path, required=True,
        help="sar_test_raw.zip with dataset_det/test/rgb_####.jpg",
    )
    parser.add_argument("--stage1", type=Path, default=Path("runs/stage1/exp01.pt"))
    parser.add_argument("--stage2", type=Path, default=Path("runs/stage2/exp01.pt"))
    parser.add_argument("--out", type=Path,
                        default=Path("runs/exp01/cascade_eval_raw_per_image.csv"))
    parser.add_argument("--stage1-threshold", type=float, default=0.05)
    parser.add_argument("--person-threshold", type=float, default=0.5)
    parser.add_argument("--proposal-min-distance", type=float, default=1.0)
    parser.add_argument("--max-proposals", type=int, default=75)
    args = parser.parse_args()

    split_dir = args.data / "stage1" / "test"
    index_path = split_dir / "index.csv"
    if not index_path.is_file():
        raise FileNotFoundError(f"Missing test index: {index_path}")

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

    fields = [
        "image", "agl", "gt_people", "proposals", "predicted_people",
        "tp", "fp", "fn", "stage1_covered_gt",
    ]
    records = []
    raw_zip = ZipFile(args.raw_zip) if args.raw_zip else None
    try:
        raw_frames = {}
        raw_members = set()
        if raw_zip:
            frames_member = "dataset_det/test/frames.csv"
            with raw_zip.open(frames_member) as frame_file:
                frame_text = io.TextIOWrapper(frame_file, encoding="utf-8-sig")
                raw_frames = {
                    int(frame["frame"]): frame
                    for frame in csv.DictReader(frame_text)
                }
            raw_members = set(raw_zip.namelist())

        with index_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            for row in csv.DictReader(csv_file):
                relative_image = row["image"]
                gt_boxes = json.loads(row["boxes_960x540"])
                gt_people = int(row["num_people"])
                if len(gt_boxes) != gt_people:
                    raise ValueError(
                        f"{relative_image}: num_people={gt_people}, "
                        f"but boxes_960x540 has {len(gt_boxes)} boxes"
                    )

                if raw_zip:
                    frame_number = int(Path(relative_image).stem)
                    frame_info = raw_frames.get(frame_number)
                    if frame_info is None:
                        raise ValueError(f"No frames.csv entry for frame {frame_number}")
                    if int(frame_info["num_people"]) != gt_people:
                        raise ValueError(
                            f"Frame mapping mismatch at {relative_image}: "
                            f"index.csv has {gt_people} people, "
                            f"frames.csv has {frame_info['num_people']}"
                        )
                    if abs(float(frame_info["agl"]) - float(row["agl"])) > 0.11:
                        raise ValueError(
                            f"Frame mapping mismatch at {relative_image}: "
                            f"index.csv agl={row['agl']}, "
                            f"frames.csv agl={frame_info['agl']}"
                        )
                    raw_member = f"dataset_det/test/rgb_{frame_number:04d}.jpg"
                    if raw_member not in raw_members:
                        raise FileNotFoundError(f"Missing raw image in ZIP: {raw_member}")
                    with raw_zip.open(raw_member) as image_file:
                        rgb = np.asarray(Image.open(image_file).convert("RGB"))
                else:
                    image_path = split_dir / relative_image
                    rgb = np.asarray(Image.open(image_path).convert("RGB"))

                proposals, predicted, tp, fp, fn, stage1_covered_gt = evaluate_image(
                    rgb, gt_boxes, stage1_model, stage2_model, person_idx,
                    device, args.stage1_threshold, args.person_threshold,
                    args.proposal_min_distance, args.max_proposals,
                )
                records.append({
                    "image": relative_image,
                    "agl": float(row["agl"]),
                    "gt_people": gt_people,
                    "proposals": proposals,
                    "predicted_people": predicted,
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "stage1_covered_gt": stage1_covered_gt,
                })
                if len(records) % 25 == 0:
                    print(f"processed {len(records)} images", flush=True)
    finally:
        if raw_zip:
            raw_zip.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    totals = {key: sum(record[key] for record in records)
              for key in ("tp", "fp", "fn", "stage1_covered_gt")}
    total_gt = sum(record["gt_people"] for record in records)
    precision = totals["tp"] / max(1, totals["tp"] + totals["fp"])
    recall = totals["tp"] / max(1, totals["tp"] + totals["fn"])
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    empty_images = [record for record in records if record["gt_people"] == 0]
    empty_with_fp = sum(record["fp"] > 0 for record in empty_images)
    if args.raw_zip:
        crop_w = crop_h = STAGE2_CROP_SOURCE
    else:
        crop_w = max(1, int(round(STAGE2_CROP_SOURCE * IMAGE_W / 1920)))
        crop_h = max(1, int(round(STAGE2_CROP_SOURCE * IMAGE_H / 1080)))

    print(f"device={device}; images={len(records)}")
    print(f"TP={totals['tp']} FP={totals['fp']} FN={totals['fn']}")
    stage1_recall = totals["stage1_covered_gt"] / max(1, total_gt)
    print(
        f"stage1_covered_gt={totals['stage1_covered_gt']}/{total_gt} "
        f"stage1_gt_coverage_recall={stage1_recall:.4f}"
    )
    print(f"precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}")
    print(
        f"empty_images={len(empty_images)}; "
        f"empty_images_with_false_positives={empty_with_fp}"
    )
    print("input_source=1920x1080 original images from raw ZIP")
    print(
        f"stage1_threshold={args.stage1_threshold}; "
        f"proposal_min_distance={args.proposal_min_distance}; "
        f"max_proposals={args.max_proposals}; "
        f"person_threshold={args.person_threshold}"
    )
    print(
        f"matching_rule=GT box center covered by a positive Stage 2 crop "
        f"({crop_w}x{crop_h} pixels for the evaluated input)"
    )
    print(f"per_image_results={args.out}")

    for bucket in ("agl_le_40m", "agl_40_to_80m", "agl_gt_80m"):
        bucket_records = [r for r in records if agl_bucket(r["agl"]) == bucket]
        bucket_tp = sum(r["tp"] for r in bucket_records)
        bucket_fn = sum(r["fn"] for r in bucket_records)
        if bucket_records:
            bucket_recall = bucket_tp / max(1, bucket_tp + bucket_fn)
            print(f"{bucket}_images={len(bucket_records)} recall={bucket_recall:.4f}")


if __name__ == "__main__":
    main()
