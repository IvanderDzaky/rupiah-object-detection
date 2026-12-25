"""Train configured detectors sequentially and evaluate on the held-out test split."""
import argparse
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import RTDETR, YOLO
from dataset_paths import load_dataset_config, resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=int, help="Override epoch count without editing config")
    p.add_argument("--dry-run", action="store_true", help="Run one epoch per configured model")
    p.add_argument("--model", help="Run only this configured model name, e.g. yolov8s")
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_yaml = resolve_path(cfg["dataset"]["data_yaml"], config_path.parent.parent)
    data, data_cfg = load_dataset_config(data_yaml)
    if not data.is_file():
        p.error(f"Dataset YAML not found: {data}. Run download_dataset.py first.")
    normalized_yaml = data.parent / "data.ultralytics.yaml"
    normalized_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding="utf-8")
    root = resolve_path(cfg["paths"]["runs"], config_path.parent.parent); table_dir = resolve_path(cfg["paths"]["tables"], config_path.parent.parent)
    root.mkdir(parents=True, exist_ok=True); table_dir.mkdir(parents=True, exist_ok=True)
    train = dict(cfg["train"])
    train["epochs"] = 1 if a.dry_run else (a.epochs or train["epochs"])
    common = {k: v for k, v in train.items() if k not in {"device"}}
    device = train["device"]
    if device == "auto":
        import torch
        device = 0 if torch.cuda.is_available() else "cpu"
    records = []
    models = [item for item in cfg["models"] if not a.model or item["name"] == a.model]
    if not models:
        p.error(f"No configured model named {a.model!r}")
    for item in models:
        name, weights = item["name"], item["weights"]
        run = root / name
        checkpoint = run / "weights" / "last.pt"
        if a.resume and not checkpoint.is_file():
            p.error(f"Resume checkpoint not found: {checkpoint}")
        model_weights = str(checkpoint) if a.resume else weights
        model = RTDETR(model_weights) if "rtdetr" in name.lower() else YOLO(model_weights)
        model.train(data=str(normalized_yaml), project=str(root), name=name, exist_ok=True,
                    device=device, resume=a.resume, **common)
        metrics = model.val(data=str(normalized_yaml), split=cfg["eval"]["split"], imgsz=train["imgsz"],
                            batch=train["batch"], device=device, conf=cfg["eval"]["conf"],
                            iou=cfg["eval"]["iou"], plots=True, project=str(run), name="test")
        box = metrics.box
        records.append({"model": name, "weights": weights, "split": cfg["eval"]["split"],
                        "precision": float(box.mp), "recall": float(box.mr),
                        "mAP50": float(box.map50), "mAP50_95": float(box.map),
                        "train_run": str(run), "test_run": str(run / "test")})
        pd.DataFrame(records).to_csv(table_dir / "evaluation_summary.csv", index=False)
        df = pd.DataFrame(records)
        widths = [max(len(str(x)), *(len(str(v)) for v in df[col])) for col, x in zip(df.columns, df.columns)]
        lines = ["| " + " | ".join(str(x).ljust(w) for x, w in zip(df.columns, widths)) + " |",
                 "| " + " | ".join("-" * w for w in widths) + " |"]
        lines.extend("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |" for row in df.itertuples(index=False, name=None))
        (table_dir / "evaluation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{name}: mAP50={box.map50:.4f}, mAP50-95={box.map:.4f}")


if __name__ == "__main__":
    main()
