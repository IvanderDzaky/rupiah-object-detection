"""Run trained model predictions on smartphone photos in data/custom_test/."""
import argparse
from pathlib import Path

import yaml
from ultralytics import RTDETR, YOLO
from dataset_paths import resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--model", choices=["all", "yolov8s", "yolo11s", "rtdetr-l"], default="all")
    p.add_argument("--source", default="data/custom_test")
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo = config_path.parent.parent
    source = resolve_path(a.source, repo)
    if not source.exists() or not any(x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"} for x in source.glob("*")):
        p.error(f"No supported images found in {source}")
    for item in cfg["models"]:
        if a.model != "all" and item["name"] != a.model:
            continue
        weights = resolve_path(cfg["paths"]["runs"], repo) / item["name"] / "weights" / "best.pt"
        if not weights.exists():
            p.error(f"Trained weights missing: {weights}")
        model = RTDETR(str(weights)) if "rtdetr" in item["name"].lower() else YOLO(str(weights))
        saved = model.predict(source=str(source), imgsz=cfg["train"]["imgsz"], save=True,
                              project=str(resolve_path("runs/custom_predictions", repo)), name=item["name"], exist_ok=True)
        print(f"{item['name']}: {len(saved)} images → {repo / 'runs/custom_predictions' / item['name']}")


if __name__ == "__main__":
    main()
