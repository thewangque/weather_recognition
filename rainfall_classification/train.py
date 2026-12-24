"""Train the YOLO26m baseline from the paper's comparison table."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from report_paths import project_path
from ultralytics import YOLO

from framework import make_rainfall_trainer
from vgg_area_fusion import CLASSES

HERE = Path(__file__).resolve().parent
DEFAULT_DATA = HERE.parent / "processed_rainfall_dataset_temporal3"
DEFAULT_WEIGHTS = HERE / "weights" / "yolo26m-cls.pt"
RUNS_DIR = HERE / "runs"

RADAR_AUGMENTATION = dict(
    hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
    degrees=0.0, translate=0.05, scale=0.0, shear=0.0, perspective=0.0,
    fliplr=0.5, flipud=0.5, auto_augment=None, erasing=0.0, mixup=0.0, cutmix=0.0,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--experiment", choices=("baseline_m",), default="baseline_m")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be in [0, 1)")
    return args


def validate_dataset(root: Path):
    root = root.resolve()
    if (root / "BUILD_INCOMPLETE").exists():
        raise RuntimeError(f"Dataset preprocessing is incomplete: {root}")
    counts = {}
    for split in ("train", "val", "test"):
        for name in CLASSES:
            folder = root / split / name
            if not folder.is_dir():
                raise FileNotFoundError(f"Dataset directory not found: {folder}")
            counts[f"{split}/{name}"] = sum(
                path.suffix.lower() in {".png", ".jpg", ".jpeg"} for path in folder.iterdir()
            )
    return root, counts


def main():
    args = parse_args()
    data, counts = validate_dataset(args.data)
    if not DEFAULT_WEIGHTS.is_file():
        raise FileNotFoundError(f"Model file not found: {DEFAULT_WEIGHTS}")
    model = YOLO(str(DEFAULT_WEIGHTS))

    run_name = args.name or f"{args.experiment}_seed{args.seed}"
    output = RUNS_DIR / run_name
    output.mkdir(parents=True, exist_ok=False)
    epochs = 1 if args.smoke_test else args.epochs
    batch = min(args.batch, 2) if args.smoke_test else args.batch
    manifest = vars(args) | {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": project_path(data), "source": project_path(DEFAULT_WEIGHTS), "counts": counts,
        "pretrained": project_path(DEFAULT_WEIGHTS), "class_weights": "none",
        "epochs_used": epochs, "batch_used": batch, "augmentation_profile": "radar_light",
        "torch": torch.__version__, "cuda": torch.version.cuda,
    }
    (output / "experiment.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    model.train(
        trainer=make_rainfall_trainer(), data=str(data), epochs=epochs, batch=batch,
        imgsz=args.imgsz, device=args.device, workers=args.workers, project=str(RUNS_DIR), name=run_name,
        exist_ok=True, optimizer="Adam", lr0=args.lr0, lrf=0.01, weight_decay=args.weight_decay,
        patience=args.patience, save=True, plots=True, seed=args.seed, deterministic=True,
        pretrained=str(DEFAULT_WEIGHTS), dropout=args.dropout, **RADAR_AUGMENTATION,
    )
    best = output / "weights" / "best.pt"
    print(f"Training finished: {best}")
    print(f'Evaluation command: python evaluate.py --model "{best}" --data "{data}"')


if __name__ == "__main__":
    main()
