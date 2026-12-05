"""Plot evaluation and speed summaries; render a per-image model prediction grid."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from ultralytics import RTDETR, YOLO
from dataset_paths import resolve_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--images", nargs="*", help="Images for qualitative comparison")
    p.add_argument("--max-images", type=int, default=6)
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo = config_path.parent.parent
    figs = resolve_path(cfg["paths"]["figures"], repo); tables = resolve_path(cfg["paths"]["tables"], repo)
    figs.mkdir(parents=True, exist_ok=True)
    ev = tables / "evaluation_summary.csv"
    if ev.exists():
        df = pd.read_csv(ev).set_index("model")
        ax = df[["mAP50", "mAP50_95"]].plot(kind="bar", figsize=(10, 6), ylim=(0, 1), rot=0)
        ax.set_ylabel("Score"); ax.set_title("Perbandingan performa deteksi")
        plt.tight_layout(); plt.savefig(figs / "map_comparison.png", dpi=300); plt.close()
    speed = tables / "speed_benchmark.csv"
    if speed.exists():
        df = pd.read_csv(speed)
        ax = df.plot(x="model", y="fps", kind="bar", legend=False, figsize=(9, 5), rot=0)
        ax.set_ylabel("FPS"); ax.set_title("Kecepatan inferensi")
        plt.tight_layout(); plt.savefig(figs / "fps_comparison.png", dpi=300); plt.close()
    images = [Path(x) for x in (a.images or [])]
    if not images:
        custom = resolve_path("data/custom_test", repo)
        images = sorted(x for x in custom.glob("*") if x.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})[:a.max_images]
    if images:
        ncols = min(3, len(images)); fig, axes = plt.subplots(len(cfg["models"]), ncols, figsize=(5*ncols, 4*len(cfg["models"])), squeeze=False)
        for r, item in enumerate(cfg["models"]):
            path = resolve_path(cfg["paths"]["runs"], repo) / item["name"] / "weights" / "best.pt"
            model = RTDETR(str(path)) if "rtdetr" in item["name"].lower() else YOLO(str(path))
            for c in range(ncols):
                ax = axes[r, c]
                if c >= len(images):
                    ax.axis("off"); continue
                result = model.predict(str(images[c]), imgsz=cfg["train"]["imgsz"], verbose=False)[0]
                ax.imshow(result.plot()[..., ::-1]); ax.set_title(f"{item['name']} — {images[c].name}"); ax.axis("off")
        plt.tight_layout(); plt.savefig(figs / "prediction_grid.png", dpi=300, bbox_inches="tight"); plt.close()
    print(f"Figures saved to {figs}")


if __name__ == "__main__":
    main()
