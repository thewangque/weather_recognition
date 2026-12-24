#!/usr/bin/env python3
"""Quantify radar echo features on a fixed spatial grid.

Pipeline: pseudocolor radar image -> nearest-color dBZ lookup -> grayscale encoding ->
low-reflectivity masking -> fixed-grid tiles -> area features and geographic mapping.

Example:
    python system/radar_feature_preprocessing.py \
        --input weather_radar_data \
        --output processed_data \
        --geo-map geo_mapping.txt

Accept an image or a directory of consecutive frames sorted by filename.
A tile keeps the same spatial_id at the same row and column across frames.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

if __package__:
    from .output_paths import project_path
else:
    from output_paths import project_path

# Default composite radar palette. Use --lut-csv when the product uses another palette.
# Format: dBZ mapped to (R, G, B).
DEFAULT_DBZ_LUT: dict[float, tuple[int, int, int]] = {
    5: (0, 236, 236),
    10: (1, 160, 246),
    15: (1, 0, 246),
    20: (0, 239, 0),
    25: (0, 200, 0),
    30: (0, 144, 0),
    35: (255, 255, 0),
    40: (231, 192, 0),
    45: (255, 144, 2),
    50: (255, 0, 0),
    55: (166, 0, 0),
    60: (101, 0, 0),
    65: (255, 0, 255),
    70: (153, 85, 201),
    75: (255, 255, 255),
}

RAIN_CLASSES = (
    ("Light rain", 15.0, 25.0),
    ("Moderate rain", 25.0, 35.0),
    ("Heavy rain", 35.0, 45.0),
    ("Rainstorm", 45.0, 55.0),
    ("Severe rainstorm", 55.0, 75.0001),
)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Config:
    tile_size: int
    stride: int
    crop_width: int | None
    crop_height: int | None
    mask_threshold_dbz: float
    area_threshold: float
    max_dbz: float
    color_space: str
    color_distance_threshold: float | None


def natural_key(path: Path) -> list[object]:
    """Sort img_2 before img_10."""
    return [int(p) if p.isdigit() else p.lower() for p in re.split(r"(\d+)", path.name)]


def discover_images(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_SUFFIXES:
            raise ValueError(f"Unsupported image format: {input_path.suffix}")
        return [input_path]
    if not input_path.is_dir():
        raise FileNotFoundError(f"Input path not found: {input_path}")
    images = sorted(
        (p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES),
        key=natural_key,
    )
    if not images:
        raise FileNotFoundError(f"No radar images in directory: {input_path}")
    return images


def load_lut(csv_path: Path | None) -> tuple[np.ndarray, np.ndarray]:
    """Read the dBZ palette from columns dbz,r,g,b."""
    mapping = DEFAULT_DBZ_LUT.copy()
    if csv_path:
        mapping.clear()
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                mapping[float(row["dbz"])] = (int(row["r"]), int(row["g"]), int(row["b"]))
    if not mapping:
        raise ValueError("The palette LUT cannot be empty")
    ordered = sorted(mapping.items())
    dbz_values = np.asarray([item[0] for item in ordered], dtype=np.float32)
    rgb_values = np.asarray([item[1] for item in ordered], dtype=np.float32)
    return dbz_values, rgb_values


def interpolate_lut(dbz_values: np.ndarray, rgb_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate the lookup table at 1 dBZ intervals."""
    dense_dbz = np.arange(np.ceil(dbz_values.min()), np.floor(dbz_values.max()) + 1, dtype=np.float32)
    dense_rgb = np.column_stack(
        [np.interp(dense_dbz, dbz_values, rgb_values[:, channel]) for channel in range(3)]
    ).astype(np.float32)
    return dense_dbz, dense_rgb


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB to HSV with all three channels scaled to [0, 1]."""
    x = rgb.astype(np.float32) / 255.0
    maximum = x.max(axis=-1)
    minimum = x.min(axis=-1)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    valid = delta > 1e-8
    red, green, blue = x[..., 0], x[..., 1], x[..., 2]
    idx = valid & (maximum == red)
    hue[idx] = ((green[idx] - blue[idx]) / delta[idx]) % 6
    idx = valid & (maximum == green)
    hue[idx] = (blue[idx] - red[idx]) / delta[idx] + 2
    idx = valid & (maximum == blue)
    hue[idx] = (red[idx] - green[idx]) / delta[idx] + 4
    hue /= 6.0
    saturation = np.divide(delta, maximum, out=np.zeros_like(delta), where=maximum > 0)
    return np.stack((hue, saturation, maximum), axis=-1)


def colors_to_dbz(
    image_rgb: np.ndarray,
    lut_dbz: np.ndarray,
    lut_rgb: np.ndarray,
    color_space: str,
    distance_threshold: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Map each pixel to the nearest palette entry and return the valid-color mask."""
    source = image_rgb.astype(np.float32)
    palette = lut_rgb.astype(np.float32)
    if color_space == "hsv":
        source = rgb_to_hsv(source)
        palette = rgb_to_hsv(palette)
        # Give hue more weight to reduce the effect of compression on brightness.
        scale = np.asarray((360.0, 100.0, 100.0), dtype=np.float32)
        source, palette = source * scale, palette * scale

    flat = source.reshape(-1, 3)
    dbz_flat = np.empty(flat.shape[0], dtype=np.float32)
    min_distance = np.empty(flat.shape[0], dtype=np.float32)
    chunk_size = 200_000
    for start in range(0, flat.shape[0], chunk_size):
        chunk = flat[start : start + chunk_size]
        distances = np.sum((chunk[:, None, :] - palette[None, :, :]) ** 2, axis=2)
        nearest = np.argmin(distances, axis=1)
        dbz_flat[start : start + len(chunk)] = lut_dbz[nearest]
        min_distance[start : start + len(chunk)] = np.sqrt(distances[np.arange(len(chunk)), nearest])

    valid = np.ones_like(min_distance, dtype=bool)
    if distance_threshold is not None:
        valid = min_distance <= distance_threshold
    return dbz_flat.reshape(image_rgb.shape[:2]), valid.reshape(image_rgb.shape[:2])


def dbz_to_gray(dbz: np.ndarray, max_dbz: float) -> np.ndarray:
    """Scale reflectivity from 0-75 dBZ to 0-255 grayscale."""
    return np.rint(np.clip(dbz, 0.0, max_dbz) * 255.0 / max_dbz).astype(np.uint8)


def pseudocolor_to_reflectivity(
    image_path: Path,
    config: Config,
    lut_dbz: np.ndarray,
    lut_rgb: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a pseudocolor radar image to reflectivity and validity arrays.

    Processing steps:
    1. Read the image in RGB.
    2. Use nearest RGB or HSV palette lookup to recover dBZ.
    3. Map reflectivity linearly to grayscale.
    4. Mask values below 15 dBZ before calculating echo statistics.

    Return RGB, reflectivity, gray reflectivity, the valid-color mask,
    and the valid-echo mask.
    """
    rgb = np.asarray(Image.open(image_path).convert("RGB"))
    target_h = config.crop_height or rgb.shape[0]
    target_w = config.crop_width or rgb.shape[1]
    if target_h > rgb.shape[0] or target_w > rgb.shape[1]:
        raise ValueError(
            f"Crop {target_w}x{target_h} exceeds image dimensions "
            f"{rgb.shape[1]}x{rgb.shape[0]}: {image_path}"
        )
    rgb = rgb[:target_h, :target_w]

    reflectivity_dbz, valid_color = colors_to_dbz(
        rgb,
        lut_dbz,
        lut_rgb,
        config.color_space,
        config.color_distance_threshold,
    )
    reflectivity_gray = dbz_to_gray(reflectivity_dbz, config.max_dbz)
    echo_mask = valid_color & (reflectivity_dbz >= config.mask_threshold_dbz)
    return rgb, reflectivity_dbz, reflectivity_gray, valid_color, echo_mask


def load_geo_mapping(path: Path | None) -> dict[str, str]:
    """Read col1_row5.png location text or a filename,location CSV."""
    if path is None:
        return {}
    mapping: dict[str, str] = {}
    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                mapping[row["filename"].strip()] = row["location"].strip()
    else:
        with path.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                parts = line.strip().split(maxsplit=1)
                if len(parts) == 2:
                    mapping[parts[0]] = parts[1]
    return mapping


def lookup_location(mapping: dict[str, str], row: int, col: int) -> str:
    # Support both zero-based and one-based tile names.
    for name in (f"col{col}_row{row}.png", f"col{col + 1}_row{row + 1}.png"):
        if name in mapping:
            return mapping[name]
    return ""


def classify_by_area(dbz: np.ndarray, valid_mask: np.ndarray, threshold: float) -> str:
    """Select the highest class meeting the full-tile area threshold."""
    denominator = dbz.size
    for name, low, _ in reversed(RAIN_CLASSES):
        ratio = np.count_nonzero(valid_mask & (dbz >= low)) / denominator
        if ratio >= threshold:
            return name
    return "No valid rainfall"


def quantify_tile(
    dbz: np.ndarray,
    valid_color: np.ndarray,
    config: Config,
) -> tuple[dict[str, object], np.ndarray, np.ndarray]:
    rain_mask = valid_color & (dbz >= config.mask_threshold_dbz)
    gray = dbz_to_gray(dbz, config.max_dbz)
    gray_masked = np.where(rain_mask, gray, 0).astype(np.uint8)
    valid_values = dbz[rain_mask]
    features: dict[str, object] = {
        "valid_color_ratio": float(valid_color.mean()),
        "rain_area_ratio": float(rain_mask.mean()),
        "mean_dbz": float(valid_values.mean()) if valid_values.size else 0.0,
        "max_dbz": float(valid_values.max()) if valid_values.size else 0.0,
        "std_dbz": float(valid_values.std()) if valid_values.size else 0.0,
        "primary_class": classify_by_area(dbz, valid_color, config.area_threshold),
    }
    for name, low, high in RAIN_CLASSES:
        key = {"Light rain": "light", "Moderate rain": "moderate", "Heavy rain": "heavy", "Rainstorm": "storm", "Severe rainstorm": "severe"}[name]
        features[f"{key}_area_ratio"] = float(np.mean(valid_color & (dbz >= low) & (dbz < high)))
    return features, gray_masked, rain_mask


def iter_tiles(height: int, width: int, tile_size: int, stride: int) -> Iterable[tuple[int, int, int, int]]:
    for top in range(0, height - tile_size + 1, stride):
        for left in range(0, width - tile_size + 1, stride):
            yield top // stride, left // stride, top, left


def process_frame(
    image_path: Path,
    frame_index: int,
    output_dir: Path,
    config: Config,
    lut_dbz: np.ndarray,
    lut_rgb: np.ndarray,
    geo_mapping: dict[str, str],
) -> list[dict[str, object]]:
    # Convert the raw pseudocolor radar image before tiling.
    rgb, dbz, gray, valid_color, echo_mask = pseudocolor_to_reflectivity(
        image_path, config, lut_dbz, lut_rgb
    )
    target_h, target_w = dbz.shape

    frame_name = f"frame_{frame_index:05d}_{image_path.stem}"
    frame_dir = output_dir / "frames" / frame_name
    tile_dir = frame_dir / "tiles"
    tile_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(frame_dir / "radar_rgb_cropped.png")
    Image.fromarray(gray).save(frame_dir / "reflectivity_gray.png")
    Image.fromarray((echo_mask * 255).astype(np.uint8)).save(frame_dir / "valid_mask.png")
    np.save(frame_dir / "reflectivity_dbz.npy", dbz.astype(np.float32))

    records: list[dict[str, object]] = []
    source_path = project_path(image_path)
    for row, col, top, left in iter_tiles(target_h, target_w, config.tile_size, config.stride):
        bottom, right = top + config.tile_size, left + config.tile_size
        tile_dbz = dbz[top:bottom, left:right]
        tile_valid = valid_color[top:bottom, left:right]
        features, tile_gray, tile_mask = quantify_tile(tile_dbz, tile_valid, config)
        spatial_id = f"col{col}_row{row}"
        np.savez_compressed(
            tile_dir / f"{spatial_id}.npz",
            dbz=tile_dbz.astype(np.float32),
            gray=tile_gray,
            mask=tile_mask,
        )
        Image.fromarray(tile_gray).save(tile_dir / f"{spatial_id}.png")
        records.append(
            {
                "frame_index": frame_index,
                "frame_name": frame_name,
                "source_path": source_path,
                "spatial_id": spatial_id,
                "row": row,
                "col": col,
                "left": left,
                "top": top,
                "right": right,
                "bottom": bottom,
                "location": lookup_location(geo_mapping, row, col),
                **features,
            }
        )
    return records


def write_feature_csv(path: Path, records: list[dict[str, object]]) -> None:
    if not records:
        raise ValueError("No tiles generated. Check the crop, tile size, and stride.")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize radar reflectivity features on a fixed grid.")
    parser.add_argument("--input", type=Path, required=True, help="Radar image file or a directory of consecutive frames")
    parser.add_argument("--output", type=Path, required=True, help="Preprocessing output directory")
    parser.add_argument("--lut-csv", type=Path, help="Custom palette CSV with dbz,r,g,b columns")
    parser.add_argument("--geo-map", type=Path, help="Tile-to-location mapping in TXT or CSV format")
    parser.add_argument("--tile-size", type=int, default=40)
    parser.add_argument("--stride", type=int, default=40, help="Tiles overlap when the stride is smaller than the tile size.")
    parser.add_argument("--crop-width", type=int, default=960, help="Crop width in pixels. Use 0 to keep the full width.")
    parser.add_argument("--crop-height", type=int, default=760, help="Crop height in pixels. Use 0 to keep the full height.")
    parser.add_argument("--mask-threshold-dbz", type=float, default=15.0)
    parser.add_argument("--area-threshold", type=float, default=0.05, help="Minimum class area ratio, default 5%%")
    parser.add_argument("--max-dbz", type=float, default=75.0)
    parser.add_argument("--color-space", choices=("rgb", "hsv"), default="rgb")
    parser.add_argument(
        "--color-distance-threshold",
        type=float,
        default=45.0,
        help="Reject colors beyond this palette distance. A negative value disables filtering.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.tile_size <= 0 or args.stride <= 0 or args.stride > args.tile_size:
        raise ValueError("tile-size must be positive, and stride must be between 1 and tile-size")
    if not 0.0 <= args.area_threshold <= 1.0:
        raise ValueError("area-threshold must be between 0 and 1")
    config = Config(
        tile_size=args.tile_size,
        stride=args.stride,
        crop_width=args.crop_width or None,
        crop_height=args.crop_height or None,
        mask_threshold_dbz=args.mask_threshold_dbz,
        area_threshold=args.area_threshold,
        max_dbz=args.max_dbz,
        color_space=args.color_space,
        color_distance_threshold=(
            None if args.color_distance_threshold is not None and args.color_distance_threshold < 0
            else args.color_distance_threshold
        ),
    )

    images = discover_images(args.input)
    lut_dbz, lut_rgb = interpolate_lut(*load_lut(args.lut_csv))
    geo_mapping = load_geo_mapping(args.geo_map)
    args.output.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, object]] = []
    for frame_index, image_path in enumerate(images):
        frame_records = process_frame(
            image_path, frame_index, args.output, config, lut_dbz, lut_rgb, geo_mapping
        )
        all_records.extend(frame_records)
        print(f"[{frame_index + 1}/{len(images)}] {image_path.name}: {len(frame_records)} tiles")

    write_feature_csv(args.output / "slice_features.csv", all_records)
    metadata = {
        "module": "Radar echo feature quantization",
        "config": asdict(config),
        "input": project_path(args.input),
        "frame_count": len(images),
        "slice_count": len(all_records),
        "slices_per_frame": len(all_records) // len(images),
        "temporal_alignment_key": "spatial_id",
        "lut_source": project_path(args.lut_csv) if args.lut_csv else "built-in",
        "geo_mapping_source": project_path(args.geo_map) if args.geo_map else None,
        "rain_classes": [
            {"name": name, "min_dbz": low, "max_dbz": high if high <= 75 else 75}
            for name, low, high in RAIN_CLASSES
        ],
    }
    with (args.output / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)

    print(f"Processed {len(images)} frames and {len(all_records)} tiles")
    print(f"Feature table: {(args.output / 'slice_features.csv').resolve()}")


if __name__ == "__main__":
    main()
