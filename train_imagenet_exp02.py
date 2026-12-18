"""FP32 ImageNet fine-tuning and matched CE/KD training on Stage 2 crops."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.models import resnet50, resnet18, ResNet50_Weights, ResNet18_Weights
import hashlib
import torch.nn.functional as F
import torchvision.transforms.functional as TF

from stage1_train import enhance_lab_dog
from stage2_train import evaluate


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class TeacherData(Dataset):
    def __init__(self, records, augment=False):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, label, _ = self.records[index]
        with Image.open(path) as im:
            image = Image.fromarray(enhance_lab_dog(np.asarray(im.convert("RGB"))))
        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
        return TF.to_tensor(image), label



class ImageNetStage2(nn.Module):
    def __init__(self, arch, pretrained=False):
        super().__init__()
        factory, weights = {
            "resnet50": (resnet50, ResNet50_Weights.IMAGENET1K_V2),
            "resnet18": (resnet18, ResNet18_Weights.IMAGENET1K_V1),
        }[arch]
        self.network = factory(weights=weights if pretrained else None)
        self.network.fc = nn.Linear(self.network.fc.in_features, 2)
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1,3,1,1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(1,3,1,1))
        self.origin = str(weights)

    def forward(self, x):
        return self.network((x.float()-self.mean)/self.std)


def load_model(ck, device):
    if ck.get("pipeline") != "imagenet_stage2_v2":
        raise ValueError("Use an ImageNet exp02 checkpoint")
    model = ImageNetStage2(ck["architecture"])
    model.load_state_dict(ck["model"], strict=True)
    return model.float().to(device).eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["teacher","ce","kd"], default="teacher")
    p.add_argument("--teacher", type=Path)
    p.add_argument("--alpha", type=float, default=.5)
    p.add_argument("--temperature", type=float, default=3.)
    p.add_argument("--data", type=Path, default=Path("data/dataset_stages"))
    p.add_argument("--splits", type=Path, default=Path("data/distillation_splits/exp01"))
    p.add_argument("--neg-root", type=Path, default=Path("data/mined_stage2_hard_negatives/exp02"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.mode == "kd" and not args.teacher:
        p.error("KD needs --teacher")
    if args.temperature <= 0 or not 0 < args.alpha < 1 or args.epochs < 1 or args.lr <= 0:
        p.error("Check temperature, alpha, epochs and learning rate")
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    if args.out.exists():
        p.error("Output already exists. Choose a new --out path.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    heldout = {Path(v.strip()).name for v in (args.splits / "validation_sources.txt").read_text(encoding="utf-8-sig").splitlines() if v.strip()}
    records = []
    for row in read_csv(args.splits / "base_train.csv"):
        records.append((args.data / "stage2" / "train" / row["file"], int(row["label"]), Path(row["src_image"]).name))
    for row in read_csv(args.splits / "hardneg_train.csv"):
        records.append((args.neg_root / row["file"], 0, Path(row["source_image"]).name))
    if not records or any(src in heldout for _, _, src in records):
        raise ValueError("Empty records or held-out source leakage")
    missing = [str(path) for path, _, _ in records if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing[0])
    sources = sorted({src for _, _, src in records})
    random.Random(args.seed).shuffle(sources)
    if len(sources) < 2:
        raise ValueError("Need at least two source images")
    val_sources = set(sources[:max(1, round(len(sources) * 0.1))])
    train_ids = [i for i, (_, _, src) in enumerate(records) if src not in val_sources]
    val_ids = [i for i, (_, _, src) in enumerate(records) if src in val_sources]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train = DataLoader(Subset(TeacherData(records, True), train_ids), batch_size=args.batch_size,
                       shuffle=True, num_workers=args.workers)
    val = DataLoader(Subset(TeacherData(records), val_ids), batch_size=args.batch_size,
                     num_workers=args.workers)
    labels = [records[i][1] for i in train_ids]
    if set(labels) != {0, 1}:
        raise ValueError("Training requires both classes with labels 0 and 1")
    counts = np.bincount(labels, minlength=2)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(len(labels) / (2 * counts), dtype=torch.float32, device=device))

    split_hash = hashlib.sha256()
    for name in ("validation_sources.txt","base_train.csv","hardneg_train.csv"):
        split_hash.update((args.splits / name).read_bytes())
    split_id = split_hash.hexdigest()
    teacher = None
    if args.mode == "kd":
        ck = torch.load(args.teacher, map_location="cpu", weights_only=True)
        if (ck.get("mode") != "teacher" or ck["architecture"] != "resnet50"
                or ck["split_id"] != split_id or set(ck["val_sources"]) != val_sources):
            raise ValueError("Teacher architecture or data split mismatch")
        teacher = load_model(ck, device)
        print("Frozen teacher:", args.teacher, "val_f1=", ck["val_f1"])
        del ck
    arch = "resnet50" if args.mode == "teacher" else "resnet18"
    torch.manual_seed(args.seed)
    model = ImageNetStage2(arch, pretrained=True).float().to(device)
    digest = hashlib.sha256()
    for tensor in model.state_dict().values():
        digest.update(tensor.detach().cpu().numpy().tobytes())
    initial = digest.hexdigest()
    print(f"mode={args.mode} weights={model.origin} dtype={next(model.parameters()).dtype} "
          f"params={sum(p.numel() for p in model.parameters())} init_sha256={initial}", flush=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    print(f"device={device}; train_crops={len(train_ids)}; val_crops={len(val_ids)}; "
          f"train_sources={len(sources)-len(val_sources)}; val_sources={len(val_sources)}; "
          f"excluded_cascade_sources={len(heldout)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in train:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = loss_fn(logits, targets)
            if teacher is not None:
                t = args.temperature
                with torch.no_grad():
                    target_probs = F.softmax(teacher(images) / t, dim=1)
                kl = F.kl_div(F.log_softmax(logits / t, dim=1), target_probs, reduction="batchmean")
                loss = (1 - args.alpha) * loss + args.alpha * t**2 * kl
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite teacher loss")
            loss.backward()
            optimizer.step()
            total += loss.item()
        scheduler.step()
        loss, acc, precision, recall, f1 = evaluate(model, val, device, 1)
        print(f"epoch={epoch}/{args.epochs} train_loss={total/len(train):.4f} "
              f"val_loss={loss:.4f} precision={precision:.4f} recall={recall:.4f} f1={f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "architecture": arch,
                        "pipeline": "imagenet_stage2_v2", "mode": args.mode,
                        "origin": model.origin, "init_sha256": initial, "split_id": split_id,
                        "input_size": (64,64), "preprocessing": "Lab CLAHE + DoG v1; ImageNet normalization in model",
                        "epochs": args.epochs, "lr": args.lr, "batch_size": args.batch_size,
                        "alpha": args.alpha if teacher is not None else 0.0,
                        "temperature": args.temperature, "teacher": str(args.teacher),
                        "val_precision": precision, "val_recall": recall,
                        "class_to_idx": {"not_person": 0, "person": 1}, "person_idx": 1,
                        "epoch": epoch, "val_f1": f1, "seed": args.seed,
                        "val_sources": sorted(val_sources)}, args.out)
    print(f"best_val_f1={best:.4f}; checkpoint={args.out}", flush=True)


if __name__ == "__main__":
    main()
