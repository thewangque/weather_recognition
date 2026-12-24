"""Portable paths for files produced by the classification scripts."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project_path(value):
    path = Path(value).absolute()
    try:
        return Path(os.path.relpath(path, ROOT)).as_posix()
    except ValueError:  # An external Windows drive has no relative path.
        return path.as_posix()


def saved_arguments(args):
    values = vars(args).copy()
    for key in ("data", "checkpoint", "resume", "evaluate"):
        if values.get(key):
            values[key] = project_path(values[key])
    return values


def restore_paths(args, state):
    # Older checkpoints saved CLI paths relative to the launching directory.
    if state.get("path_base") == "project":
        args.data = ROOT / args.data
        if hasattr(args, "checkpoint"):
            args.checkpoint = ROOT / args.checkpoint


def normalize_training_yaml(directory):
    """Ultralytics creates args.yaml from its runtime paths."""
    import yaml

    file = Path(directory) / "args.yaml"
    if not file.exists():
        return
    config = yaml.safe_load(file.read_text(encoding="utf-8"))
    for key in ("data", "model", "project", "pretrained", "save_dir"):
        value = config.get(key)
        if isinstance(value, str) and Path(value).is_absolute():
            config[key] = project_path(value)
    file.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
