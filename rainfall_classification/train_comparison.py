"""Train ResNet50, DenseNet121, MobileNetV3-Large, or VGG16-small."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch
from report_paths import project_path

from comparison_models import ARCHITECTURES, make_comparison_trainer
from train import DEFAULT_DATA, HERE, RADAR_AUGMENTATION, RUNS_DIR, validate_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=ARCHITECTURES, required=True)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--name")
    parser.add_argument("--pretrained", choices=("imagenet", "none"), default="imagenet")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    torch.hub.set_dir(str(HERE / "weights" / "torchhub"))
    data, counts = validate_dataset(args.data)
    name = args.name or f"comparison_{args.model}_temporal3_seed{args.seed}"
    output = RUNS_DIR / name
    if output.exists():
        raise FileExistsError(f"Run directory already exists. Choose a new --name: {output}")
    pretrained = args.pretrained == "imagenet"
    overrides = dict(
        model=args.model, data=str(data), project=str(RUNS_DIR), name=name,
        epochs=1 if args.smoke_test else args.epochs,
        batch=min(args.batch, 2) if args.smoke_test else args.batch,
        patience=args.patience, workers=args.workers, device=args.device,
        imgsz=224, optimizer="Adam", lr0=0.001, lrf=0.01, weight_decay=0.0005,
        dropout=0.2, seed=args.seed, deterministic=True, pretrained=pretrained,
        plots=True, save=True, **RADAR_AUGMENTATION,
    )
    trainer = make_comparison_trainer(args.model, pretrained)(overrides=overrides)
    manifest = vars(args) | {
        "created_at": datetime.now().isoformat(), "data": project_path(data), "counts": counts,
        "training": overrides | {"data": project_path(data), "project": project_path(RUNS_DIR)}, "class_weights": "none", "architecture": args.model,
        "pretrained_weights": str(ARCHITECTURES[args.model][1]) if pretrained else None,
    }
    (trainer.save_dir / "experiment.json").write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    trainer.train()


if __name__ == "__main__":
    main()
