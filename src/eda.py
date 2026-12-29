"""Summarize class counts and bounding-box geometry from YOLO labels."""
import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import yaml
from dataset_paths import load_dataset_config, resolve_path


def resolve_path(value, base):
    path = Path(value)
    return (path if path.is_absolute() else base / path).resolve()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/experiment.yaml")
    p.add_argument("--split", choices=["train", "valid", "test", "all"], default="all")
    a = p.parse_args()
    config_path = Path(a.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ypath = resolve_path(cfg["dataset"]["data_yaml"], config_path.parent.parent)
    ypath, data = load_dataset_config(ypath)
    names = data["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names, key=lambda x: int(x))]
    splits = ["train", "valid", "test"] if a.split == "all" else [a.split]
    counts, boxes = Counter(), []
    for split in splits:
        split_value = data.get(split, data.get("val") if split == "valid" else None)
        if split_value is None:
            raise ValueError(f"Split '{split}' missing from {ypath}")
        image_dir = Path(split_value)
        label_dir = image_dir.parent / "labels"
        for file in label_dir.rglob("*.txt"):
            for line in file.read_text(encoding="utf-8").splitlines():
                vals = line.split()
                if len(vals) != 5 and not (len(vals) > 5 and (len(vals) - 1) % 2 == 0):
                    continue
                try:
                    cid = int(float(vals[0]))
                    if len(vals) == 5:
                        cx, cy, w, h = map(float, vals[1:])
                    else:
                        coordinates = list(map(float, vals[1:]))
                        xs, ys = coordinates[::2], coordinates[1::2]
                        min_x, max_x = min(xs), max(xs)
                        min_y, max_y = min(ys), max(ys)
                        cx, cy = (min_x + max_x) / 2, (min_y + max_y) / 2
                        w, h = max_x - min_x, max_y - min_y
                except (ValueError, OverflowError):
                    continue
                if cid < 0 or cid >= len(names) or w <= 0 or h <= 0:
                    continue
                counts[(split, names[cid])] += 1
                boxes.append({"split": split, "class": names[cid], "width": w, "height": h,
                              "area": w * h, "aspect_ratio": w / h})
    out = Path(cfg["paths"]["tables"]); figs = Path(cfg["paths"]["figures"])
    out.mkdir(parents=True, exist_ok=True); figs.mkdir(parents=True, exist_ok=True)
    count_df = pd.DataFrame([{"split": s, "class": c, "instances": n} for (s, c), n in counts.items()])
    geom = pd.DataFrame(boxes)
    count_df.to_csv(out / "class_distribution.csv", index=False)
    geom.describe(include="all").to_csv(out / "bbox_statistics.csv")
    if not count_df.empty:
        sns.set_theme(style="whitegrid")
        plt.figure(figsize=(11, 6)); sns.barplot(data=count_df, x="class", y="instances", hue="split")
        plt.title("Distribusi kelas per split"); plt.tight_layout()
        plt.savefig(figs / "class_distribution.png", dpi=300); plt.close()
        plt.figure(figsize=(10, 6)); sns.boxplot(data=geom, x="class", y="aspect_ratio", hue="split")
        plt.title("Rasio aspek bounding box"); plt.tight_layout()
        plt.savefig(figs / "bbox_aspect_ratio.png", dpi=300); plt.close()
    print(f"Images labels: {len(geom)} boxes; output {out} and {figs}")


if __name__ == "__main__":
    main()
