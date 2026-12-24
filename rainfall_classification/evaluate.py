"""Compute classification and severe-rainfall metrics on the validation or test split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from report_paths import project_path
from vgg_area_fusion import CLASSES


def safe_div(a, b):
    return float(a / b) if b else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.batch <= 0:
        parser.error("--batch must be a positive integer")

    from ultralytics import YOLO

    samples = []
    split_root = args.data.resolve() / args.split
    for label, name in enumerate(CLASSES):
        folder = split_root / name
        if not folder.is_dir():
            raise FileNotFoundError(f"Class directory not found: {folder}")
        samples.extend((path, label) for path in sorted(folder.iterdir()) if path.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not samples:
        raise RuntimeError(f"No images to evaluate: {split_root}")

    model = YOLO(str(args.model.resolve()))
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=np.int64)
    rows = []
    # Ultralytics uses the path list length as the LoadPilAndNumpy batch size.
    # Split paths explicitly to cap the batch size, including the first warmup.
    for start in range(0, len(samples), args.batch):
        batch_samples = samples[start:start + args.batch]
        results = model.predict(
            [str(path) for path, _ in batch_samples], batch=args.batch,
            device=args.device, verbose=False,
        )
        if len(results) != len(batch_samples):
            raise RuntimeError(f"Unexpected number of predictions: {len(results)} != {len(batch_samples)}")
        for (path, true_id), result in zip(batch_samples, results):
            pred_name = model.names[int(result.probs.top1)]
            pred_id = CLASSES.index(pred_name)
            matrix[true_id, pred_id] += 1
            rows.append((project_path(path), CLASSES[true_id], pred_name, float(result.probs.top1conf)))

    metrics = {}
    for index, name in enumerate(CLASSES):
        tp = int(matrix[index, index])
        fn = int(matrix[index].sum() - tp)
        fp = int(matrix[:, index].sum() - tp)
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        metrics[name] = {
            "precision": precision, "recall_pod": recall,
            "f1": safe_div(2 * precision * recall, precision + recall),
            "miss_rate": safe_div(fn, tp + fn), "far": safe_div(fp, tp + fp),
            "csi": safe_div(tp, tp + fp + fn), "support": int(matrix[index].sum()),
        }
    # Treat rainstorm and severe rainstorm as positives for severe-rainfall metrics.
    severe = (CLASSES.index("Baoyu"), CLASSES.index("Dabaoyu"))
    non_severe = tuple(i for i in range(len(CLASSES)) if i not in severe)
    warning_tp = int(sum(matrix[i, j] for i in severe for j in severe))
    warning_fn = int(sum(matrix[i, j] for i in severe for j in non_severe))
    warning_fp = int(sum(matrix[i, j] for i in non_severe for j in severe))
    report = {
        "accuracy": safe_div(np.trace(matrix), matrix.sum()),
        "macro_accuracy": float(np.mean([safe_div(matrix[i, i], matrix[i].sum()) for i in range(len(CLASSES))])),
        "macro_f1": float(np.mean([item["f1"] for item in metrics.values()])),
        "severe_warning": {
            "positive_classes": ["Baoyu", "Dabaoyu"],
            "miss_rate": safe_div(warning_fn, warning_tp + warning_fn),
            "far": safe_div(warning_fp, warning_tp + warning_fp),
            "csi": safe_div(warning_tp, warning_tp + warning_fn + warning_fp),
            "tp": warning_tp, "fn": warning_fn, "fp": warning_fp,
        },
        "classes": metrics, "confusion_matrix": matrix.tolist(), "class_order": CLASSES,
        "model": project_path(args.model), "data": project_path(args.data), "split": args.split,
    }
    output = args.output or args.model.resolve().parents[1] / f"metrics_{args.split}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    with output.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(("image", "true", "predicted", "confidence"))
        writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Evaluation results: {output}")


if __name__ == "__main__":
    main()
