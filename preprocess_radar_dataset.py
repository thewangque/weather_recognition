"""Build a demonstration three-frame rainfall dataset from raw radar PNG files."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

from system.radar_feature_preprocessing import colors_to_dbz, dbz_to_gray


ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = (960, 859)
CROP_BOX = (0, 0, 960, 760)
FRAME_INTERVAL = timedelta(minutes=6)
SEQUENCE_LENGTH = 15
TILE_SIZE = 40
STRIDE = 20
MAX_DBZ = 75.0
AREA_THRESHOLD = 0.05
BACKGROUND_GRAY_RANGE = 3
CLASS_THRESHOLDS = {"Xiaoyu": 15, "Zhongyu": 25, "Dayu": 35, "Baoyu": 45, "Dabaoyu": 55}
CLASS_TARGETS = {"Xiaoyu": 2000, "Zhongyu": 2000, "Dayu": 2000, "Baoyu": 1500, "Dabaoyu": 1000}
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass(frozen=True)
class Frame:
    path: Path
    timestamp: datetime


@dataclass(frozen=True)
class Tile:
    split: str
    sample_id: str
    frame_indices: tuple[int, int, int]
    frames: tuple[Frame, Frame, Frame]
    row: int
    col: int
    rain_class: str
    pixels: np.ndarray

    @property
    def output_path(self) -> Path:
        a, b, c = self.frame_indices
        name = f"{self.sample_id}_frames{a:02d}-{b:02d}-{c:02d}_col{self.col:02d}_row{self.row:02d}.png"
        return Path(self.split, self.rain_class, name)


def discover_frames(root: Path) -> tuple[list[Frame], int, int]:
    by_time = {}
    duplicates = skipped = 0
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = re.search(r"_cref_(\d{8}_\d{6})(?!\d)", path.stem)
        if match is None:
            match = re.search(r"(?<!\d)(\d{8}_\d{6})(?!\d)", path.stem)
        if match is None:
            skipped += 1
            continue
        try:
            timestamp = datetime.strptime(match[1], "%Y%m%d_%H%M%S")
        except ValueError:
            skipped += 1
            continue
        if timestamp in by_time:
            duplicates += 1
        else:
            by_time[timestamp] = Frame(path, timestamp)
    return [by_time[timestamp] for timestamp in sorted(by_time)], duplicates, skipped


def split_frames(frames: list[Frame]) -> dict[str, list[Frame]]:
    total = len(frames)
    if total < 3 * SEQUENCE_LENGTH:
        return {"train": frames, "val": [], "test": []}
    train_end = min(int(total * 0.80), total - 2 * SEQUENCE_LENGTH)
    val_end = min(max(int(total * 0.90), train_end + SEQUENCE_LENGTH), total - SEQUENCE_LENGTH)
    return {"train": frames[:train_end], "val": frames[train_end:val_end], "test": frames[val_end:]}


def continuous_sequences(frames: list[Frame]):
    sequence = []
    for frame in frames:
        if sequence and frame.timestamp - sequence[-1].timestamp != FRAME_INTERVAL:
            sequence.clear()
        sequence.append(frame)
        if len(sequence) == SEQUENCE_LENGTH:
            yield tuple(sequence)
            sequence.clear()


def load_palette(name: str) -> tuple[np.ndarray, np.ndarray, float | None]:
    if name == "system":
        config = json.loads((ROOT / "system" / "rainfall_config.json").read_text(encoding="utf-8"))
        palette = np.asarray(config["palette"], dtype=np.float32)
        return palette[:, 0], palette[:, 1:], config["color_distance_threshold"]

    from util.map_of_color import color_map

    levels = sorted(level for level in color_map if 0 <= level <= 95)
    colors = np.asarray([color_map[level][:3] for level in levels], dtype=np.float32)
    return np.asarray(levels, dtype=np.float32), colors, None


def preprocess_sequence(frames: tuple[Frame, ...], palette):
    levels, colors, distance_threshold = palette
    reflectivity = []
    for frame in frames:
        with Image.open(frame.path) as image:
            if image.size != IMAGE_SIZE:
                raise ValueError(f"{frame.path}: expected {IMAGE_SIZE}, found {image.size}")
            rgb = np.asarray(image.crop(CROP_BOX).convert("RGB"))
        dbz, valid = colors_to_dbz(rgb, levels, colors, "rgb", distance_threshold)
        reflectivity.append(np.where(valid, dbz, 0.0))

    dbz = np.stack(reflectivity)
    # Match the original static-background rule in the inverse95 grayscale domain.
    inverse_gray = np.rint((1.0 - np.clip(dbz, 0.0, 95.0) / 95.0) * 255.0).astype(np.uint8)
    spatially_active = np.ptp(inverse_gray, axis=0) >= BACKGROUND_GRAY_RANGE
    echoes = spatially_active & (dbz >= min(CLASS_THRESHOLDS.values()))
    gray = np.where(echoes, dbz_to_gray(dbz, MAX_DBZ), 0).astype(np.uint8)
    return dbz, echoes, gray


def tile_labels(dbz: np.ndarray, echoes: np.ndarray) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(dbz, (TILE_SIZE, TILE_SIZE))[::STRIDE, ::STRIDE]
    valid = np.lib.stride_tricks.sliding_window_view(echoes, (TILE_SIZE, TILE_SIZE))[::STRIDE, ::STRIDE]
    labels = np.full(windows.shape[:2], "", dtype=object)
    for rain_class, threshold in CLASS_THRESHOLDS.items():
        meets_threshold = (valid & (windows >= threshold)).mean(axis=(-1, -2)) >= AREA_THRESHOLD
        labels[meets_threshold] = rain_class
    return labels


def collect_tiles(splits, palette, max_sequences: int, max_per_class: int, seed: int):
    quotas = {
        (split, label): min(round(CLASS_TARGETS[label] * ratio), max_per_class)
        for split, ratio in SPLIT_RATIOS.items()
        for label in CLASS_THRESHOLDS
    }
    reservoirs = {key: [] for key in quotas}
    seen, sequence_counts = Counter(), Counter()
    rng = random.Random(seed)
    for split, frames in splits.items():
        sequences = islice(continuous_sequences(frames), max_sequences or None)
        for index, sequence in enumerate(sequences, 1):
            sequence_counts[split] += 1
            sample_id = f"sample_{index}"
            dbz, echoes, gray = preprocess_sequence(sequence, palette)
            for target in range(2, SEQUENCE_LENGTH):
                labels = tile_labels(dbz[target], echoes[target])
                for row, col in np.argwhere(labels != ""):
                    rain_class = labels[row, col]
                    key = split, rain_class
                    bucket = reservoirs[key]
                    seen[key] += 1
                    slot = len(bucket) if len(bucket) < quotas[key] else rng.randrange(seen[key])
                    if slot >= quotas[key]:
                        continue

                    top, left = row * STRIDE, col * STRIDE
                    pixels = gray[target - 2 : target + 1, top : top + TILE_SIZE, left : left + TILE_SIZE]
                    tile = Tile(
                        split, sample_id, (target - 1, target, target + 1),
                        sequence[target - 2 : target + 1], int(row), int(col), rain_class,
                        np.moveaxis(pixels, 0, -1).copy(),
                    )
                    if slot == len(bucket):
                        bucket.append(tile)
                    else:
                        bucket[slot] = tile
            print(f"{split}: processed {sample_id} ({sequence[0].timestamp.isoformat()})", flush=True)
    return reservoirs, seen, sequence_counts


def save_dataset(output: Path, source: Path, reservoirs, metadata: dict) -> int:
    tiles = sorted(
        (tile for bucket in reservoirs.values() for tile in bucket),
        key=lambda tile: (tile.split, tile.frames[-1].timestamp, tile.row, tile.col),
    )
    if not tiles:
        raise ValueError("No valid triplets were found. Check the frame interval, continuity, and palette.")

    marker = output / "BUILD_INCOMPLETE"
    output.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8"):
        pass
    for split, rain_class in reservoirs:
        (output / split / rain_class).mkdir(parents=True)
    fields = (
        "source_paths", "source_timestamps", "output_split", "sample_id", "frame_indices",
        "row", "col", "primary_class", "output_path", "target_frame",
    )
    with (output / "temporal_triplets.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for tile in tiles:
            Image.fromarray(tile.pixels).save(output / tile.output_path)
            writer.writerow((
                "|".join(frame.path.relative_to(source).as_posix() for frame in tile.frames),
                "|".join(frame.timestamp.isoformat() for frame in tile.frames),
                tile.split, tile.sample_id, "|".join(map(str, tile.frame_indices)),
                tile.row, tile.col, tile.rain_class, tile.output_path.as_posix(), tile.frame_indices[-1],
            ))

    yaml = "path: .\ntrain: train\nval: val\ntest: test\n\nnames:\n"
    yaml += "".join(f"  {index}: {label}\n" for index, label in enumerate(CLASS_THRESHOLDS))
    (output / "rainfall.yaml").write_text(yaml, encoding="utf-8")
    metadata["generated_counts"] = {f"{split}/{label}": len(bucket) for (split, label), bucket in reservoirs.items()}
    metadata["total_images"] = len(tiles)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    marker.unlink()
    return len(tiles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "sample", help="Root of the original radar PNG archive.")
    parser.add_argument("--output", type=Path, default=ROOT / "processed_rainfall_dataset_demo", help="New or empty output directory.")
    parser.add_argument("--palette", choices=("system", "original"), default="system", help="Use the sample radar product palette or util/map_of_color.py.")
    parser.add_argument("--max-sequences-per-split", type=int, default=2, help="Limit 15-frame sequences per split. Use 0 for all.")
    parser.add_argument("--max-per-class", type=int, default=20, help="Maximum tiles per split and class.")
    parser.add_argument("--seed", type=int, default=42, help="Seed for candidate sampling.")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    if not source.is_dir():
        parser.error(f"Input directory not found: {source}")
    if output.is_relative_to(source):
        parser.error("Output must be outside the input archive.")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error(f"Output must be a new or empty directory: {output}")
    if args.max_sequences_per_split < 0 or args.max_per_class < 1:
        parser.error("Sequence limit must be non-negative and class limit must be positive.")

    frames, duplicates, skipped = discover_frames(source)
    source_splits = split_frames(frames)
    palette = load_palette(args.palette)
    reservoirs, seen, sequence_counts = collect_tiles(
        source_splits, palette, args.max_sequences_per_split, args.max_per_class, args.seed
    )
    if not any(reservoirs.values()):
        parser.error("No valid triplets were found. Check the frame interval, continuity, and palette.")
    metadata = {
        "module": "Demonstration three-frame radar tile dataset",
        "source_paths_relative_to": "the input archive specified by --input",
        "palette": args.palette,
        "color_distance_threshold": palette[2],
        "input_unique_frames": len(frames),
        "duplicates_skipped": duplicates,
        "files_without_observation_time": skipped,
        "split_policy": "Chronological frame splits before non-overlapping sequence construction.",
        "raw_frames_by_split": {split: len(items) for split, items in source_splits.items()},
        "sequences_by_split": {split: sequence_counts[split] for split in SPLIT_RATIOS},
        "max_sequences_per_split": args.max_sequences_per_split,
        "max_per_class": args.max_per_class,
        "seed": args.seed,
        "config": {
            "crop_width": CROP_BOX[2], "crop_height": CROP_BOX[3], "tile_size": TILE_SIZE,
            "stride": STRIDE, "sequence_length": SEQUENCE_LENGTH, "frame_interval_minutes": 6,
            "channels": "R=t-2,G=t-1,B=t", "paper_max_dbz": MAX_DBZ,
            "mask_threshold_dbz": min(CLASS_THRESHOLDS.values()), "area_threshold": AREA_THRESHOLD,
            "class_thresholds_dbz": CLASS_THRESHOLDS, "temporal_change_gray": BACKGROUND_GRAY_RANGE,
        },
        "seen_candidates": {f"{split}/{label}": seen[(split, label)] for split, label in reservoirs},
    }
    count = save_dataset(output, source, reservoirs, metadata)
    print(f"Saved {count} three-frame radar tiles to {output}", flush=True)


if __name__ == "__main__":
    main()
