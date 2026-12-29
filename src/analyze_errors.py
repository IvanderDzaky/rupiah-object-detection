"""Save qualitative success/failure examples by matching test predictions to YOLO labels."""
import argparse
from pathlib import Path

import yaml
from PIL import Image, ImageDraw
from ultralytics import RTDETR, YOLO

from dataset_paths import load_dataset_config, resolve_path


def iou_xyxy(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if area_a + area_b > inter else 0.0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    parser.add_argument("--model", choices=["yolov8s", "yolo11s", "rtdetr-l"], default="yolov8s")
    parser.add_argument("--iou", type=float, default=0.5, help="IoU threshold for a correct detection")
    parser.add_argument("--max-images", type=int, default=100, help="Maximum test images to analyze")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    repo = config_path.parent.parent
    data_yaml = resolve_path(cfg["dataset"]["data_yaml"], repo)
    if not data_yaml.is_file():
        parser.error(f"Dataset YAML missing: {data_yaml}")
    _, data = load_dataset_config(data_yaml)
    test_dir = Path(data["test"])
    image_paths = sorted(p for p in test_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})
    if not image_paths:
        parser.error(f"No test images found: {test_dir}")
    weights = resolve_path(cfg["paths"]["runs"], repo) / args.model / "weights" / "best.pt"
    if not weights.is_file():
        parser.error(f"Trained weights missing: {weights}. Train this model first.")
    model = (RTDETR if args.model == "rtdetr-l" else YOLO)(str(weights))
    names = model.names
    out = resolve_path("results/qualitative", repo) / args.model
    (out / "success").mkdir(parents=True, exist_ok=True)
    (out / "failure").mkdir(parents=True, exist_ok=True)
    counts = {"success": 0, "failure": 0}

    for image_path in image_paths[:args.max_images]:
        image = Image.open(image_path).convert("RGB")
        width, height = image.size
        label_path = test_dir.parent / "labels" / f"{image_path.stem}.txt"
        truth = []
        if label_path.is_file():
            for line in label_path.read_text(encoding="utf-8").splitlines():
                values = line.split()
                if len(values) == 5:
                    cid, x, y, w, h = map(float, values)
                    box = [(x - w / 2) * width, (y - h / 2) * height,
                           (x + w / 2) * width, (y + h / 2) * height]
                elif len(values) > 5 and (len(values) - 1) % 2 == 0:
                    cid, *coordinates = map(float, values)
                    xs, ys = coordinates[::2], coordinates[1::2]
                    box = [min(xs) * width, min(ys) * height,
                           max(xs) * width, max(ys) * height]
                else:
                    continue
                truth.append((int(cid), box))
        result = model.predict(image, conf=0.25, iou=0.7, verbose=False)[0]
        predicted = []
        if result.boxes is not None:
            for box in result.boxes:
                predicted.append((int(box.cls.item()), box.xyxy[0].tolist(), float(box.conf.item())))

        matched_truth, matched_pred = set(), set()
        issues = []
        pairs = sorted(((iou_xyxy(gt_box, pred_box), ti, pi) for ti, (gt_cls, gt_box) in enumerate(truth)
                        for pi, (pred_cls, pred_box, _) in enumerate(predicted)), reverse=True)
        for overlap, ti, pi in pairs:
            if overlap < args.iou or ti in matched_truth or pi in matched_pred:
                continue
            matched_truth.add(ti)
            matched_pred.add(pi)
            if truth[ti][0] != predicted[pi][0]:
                issues.append((f"WRONG CLASS: {names[truth[ti][0]]} -> {names[predicted[pi][0]]}", predicted[pi][1], "red"))
        issues.extend((f"FALSE NEGATIVE: {names[cid]}", box, "orange") for ti, (cid, box) in enumerate(truth) if ti not in matched_truth)
        issues.extend((f"FALSE POSITIVE: {names[cid]} {score:.2f}", box, "magenta")
                      for pi, (cid, box, score) in enumerate(predicted) if pi not in matched_pred)
        canvas = image.copy()
        draw = ImageDraw.Draw(canvas)
        for cid, box in truth:
            draw.rectangle(box, outline="lime", width=3)
            draw.text((box[0], max(0, box[1] - 14)), f"GT {names[cid]}", fill="lime")
        for cid, box, score in predicted:
            draw.rectangle(box, outline="cyan", width=3)
            draw.text((box[0], min(height - 14, box[3] + 2)), f"Pred {names[cid]} {score:.2f}", fill="cyan")
        for index, (label, box, color) in enumerate(issues):
            draw.text((4, 4 + index * 15), label, fill=color, stroke_width=2, stroke_fill="black")
        category = "failure" if issues else "success"
        counts[category] += 1
        canvas.save(out / category / f"{image_path.stem}.jpg", quality=92)

    print(f"Saved {counts['success']} success and {counts['failure']} failure examples to {out}")


if __name__ == "__main__":
    main()
