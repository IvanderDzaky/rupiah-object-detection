"""Download and validate a versioned Roboflow object-detection dataset."""
import argparse
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv
from roboflow import Roboflow


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--version", type=int, help="Roboflow dataset version (overrides config)")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ds = cfg["dataset"]
    version = args.version or ds.get("version")
    if not version:
        parser.error("Set dataset.version in config or provide --version for reproducibility.")
    key = os.getenv("ROBOFLOW_API_KEY")
    if not key:
        parser.error("ROBOFLOW_API_KEY missing; copy .env.example to .env and set your key.")
    location = (config_path.parent.parent / ds["root"] / ds["project"]).resolve()
    project = Roboflow(api_key=key).workspace(ds["workspace"]).project(ds["project"])
    dataset = project.version(int(version)).download(ds["format"], location=str(location))
    yaml_path = Path(dataset.location) / "data.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Roboflow download has no data.yaml: {yaml_path}")
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    if not isinstance(names, list) or names != ds["expected_classes"]:
        raise ValueError(f"Unexpected class names in {yaml_path}: {names!r}")
    data["path"] = "."
    data.setdefault("valid", data.get("val"))
    data.setdefault("val", data.get("valid"))
    for split in ("train", "val", "valid", "test"):
        if split not in data or data[split] is None:
            if split == "test":
                raise ValueError(f"Missing '{split}' split in {yaml_path}")
            continue
        split_path = Path(data[split])
        if not split_path.is_absolute():
            split_path = yaml_path.parent / split_path
        if not split_path.exists():
            raise FileNotFoundError(f"Split path does not exist: {split_path}")
    yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    print(f"Validated {yaml_path}; classes={names}; dataset_version={version}")


if __name__ == "__main__":
    main()
