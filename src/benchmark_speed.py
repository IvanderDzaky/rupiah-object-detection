"""Benchmark warmed-up batch-1 inference latency, FPS, parameter count, and weight size."""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from ultralytics import RTDETR, YOLO
from dataset_paths import resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--iterations", type=int)
    p.add_argument("--warmup", type=int)
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    bench = cfg["benchmark"]
    device = bench["device"]
    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    if isinstance(device, int) and torch.cuda.is_available():
        torch.cuda.set_device(device)
    results = []
    for item in cfg["models"]:
        path = resolve_path(cfg["paths"]["runs"], config_path.parent.parent) / item["name"] / "weights" / "best.pt"
        if not path.exists():
            p.error(f"Trained weights missing: {path}")
        model = RTDETR(str(path)) if "rtdetr" in item["name"].lower() else YOLO(str(path))
        predict = lambda: model.predict(source=torch.zeros((1, 3, bench["imgsz"], bench["imgsz"]), dtype=torch.float32),
                                        imgsz=bench["imgsz"], device=device, verbose=False)
        for _ in range(a.warmup or bench["warmup"]):
            predict()
        if torch.cuda.is_available() and device != "cpu":
            torch.cuda.synchronize()
        start = time.perf_counter()
        n = a.iterations or bench["iterations"]
        for _ in range(n):
            predict()
        if torch.cuda.is_available() and device != "cpu":
            torch.cuda.synchronize()
        latency = (time.perf_counter() - start) * 1000 / n
        params = sum(x.numel() for x in model.model.parameters())
        results.append({"model": item["name"], "device": str(device), "imgsz": bench["imgsz"],
                        "latency_ms_image": latency, "fps": 1000 / latency,
                        "parameters_million": params / 1e6,
                        "weights_mb": path.stat().st_size / (1024 * 1024)})
    out = resolve_path(cfg["paths"]["tables"], config_path.parent.parent); out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(results); df.to_csv(out / "speed_benchmark.csv", index=False)
    widths = [max(len(str(x)), *(len(str(v)) for v in df[col])) for col, x in zip(df.columns, df.columns)]
    lines = ["| " + " | ".join(str(x).ljust(w) for x, w in zip(df.columns, widths)) + " |",
             "| " + " | ".join("-" * w for w in widths) + " |"]
    lines.extend("| " + " | ".join(str(v).ljust(w) for v, w in zip(row, widths)) + " |" for row in df.itertuples(index=False, name=None))
    (out / "speed_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
