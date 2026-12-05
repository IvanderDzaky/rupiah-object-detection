"""Resolve dataset configuration paths independently of the current directory."""
from pathlib import Path

import yaml


def resolve_path(value, base):
    path = Path(value)
    return (path if path.is_absolute() else Path(base) / path).resolve()


def load_dataset_config(data_yaml):
    """Return parsed YOLO data config with absolute split paths for Ultralytics."""
    yaml_path = Path(data_yaml).resolve()
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    root = resolve_path(data.get("path", "."), yaml_path.parent)
    data["path"] = str(root)
    for key in ("train", "val", "valid", "test"):
        if key not in data:
            continue
        values = data[key] if isinstance(data[key], list) else [data[key]]
        resolved = [str(resolve_path(x, root)) for x in values]
        data[key] = resolved if isinstance(data[key], list) else resolved[0]
    if "val" not in data and "valid" in data:
        data["val"] = data["valid"]
    return yaml_path, data
