"""Interactive Gradio demo for Rupiah banknote detection."""
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent
MODELS = ("yolov8s", "yolo11s", "rtdetr-l")


def detect(image, model_name, confidence, iou):
    if image is None:
        return None, [], "Unggah gambar atau ambil foto terlebih dahulu."
    try:
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                rgb = source.convert("RGB")
        elif isinstance(image, Image.Image):
            rgb = image.convert("RGB")
        else:
            rgb = Image.fromarray(np.asarray(image)).convert("RGB")
        rgb.load()
    except (OSError, ValueError, TypeError, UnidentifiedImageError):
        return None, [], "File tidak dapat dibaca sebagai gambar. Coba JPG atau PNG yang valid."

    weights = ROOT / "runs" / model_name / "weights" / "best.pt"
    if not weights.is_file():
        return rgb, [], f"Bobot {model_name} belum tersedia. Jalankan training model ini dahulu: {weights}"
    try:
        detector = (RTDETR if model_name == "rtdetr-l" else YOLO)(str(weights))
        result = detector.predict(rgb, conf=confidence, iou=iou, verbose=False)[0]
        annotated = Image.fromarray(result.plot()[:, :, ::-1])
        names = detector.names
        counts = {str(names[i]): [] for i in range(len(names))}
        total = 0
        detection_count = 0
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(names[class_id])
                score = float(box.conf.item())
                counts.setdefault(label, []).append(score)
                total += int(label)
                detection_count += 1
        table = [[nominal, len(scores), ", ".join(f"{score:.3f}" for score in scores) or "—"]
                 for nominal, scores in sorted(counts.items(), key=lambda x: int(x[0]))]
        message = (f"Terdeteksi {detection_count} lembar. Total nominal: Rp {total:,}".replace(",", ".")
                   if detection_count else "Tidak ada uang terdeteksi. Coba turunkan confidence threshold atau gunakan gambar lebih jelas.")
        return annotated, table, message
    except Exception as exc:
        return rgb, [], f"Deteksi gagal: {exc}"


with gr.Blocks(
    title="Deteksi Nominal Rupiah",
    theme=gr.themes.Base(primary_hue="emerald", secondary_hue="slate", neutral_hue="slate"),
    css="""
    .gradio-container {width: 100% !important; max-width: 1200px !important; margin: 0 auto !important;}
    .total-card input {font-size: 1.5rem !important; font-weight: 700 !important; color: #047857 !important;}
    #detect-button {min-height: 48px; font-weight: 700;}
    #details-table, #details-table .table-wrap {width: 100% !important; max-width: 100% !important; overflow-x: hidden !important;}
    """,
) as demo:
    gr.Markdown("# Deteksi Nominal Uang Rupiah\nUnggah gambar atau ambil foto untuk melihat deteksi, confidence, dan total nominal.")
    with gr.Row(equal_height=True):
        with gr.Column(scale=1, min_width=320):
            image = gr.Image(label="Gambar uang", sources=["upload", "webcam"], type="pil", height=340)
            model = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
            confidence = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
            iou = gr.Slider(0.1, 0.9, value=0.7, step=0.05, label="IoU threshold")
            run = gr.Button("Deteksi", variant="primary", elem_id="detect-button")
        with gr.Column(scale=1, min_width=320):
            output = gr.Image(label="Hasil deteksi", height=340)
            total = gr.Textbox(label="Total Nominal (Rp)", interactive=False, lines=1, max_lines=1,
                               elem_classes=["total-card"])
            table = gr.Dataframe(headers=["Nominal (Rp)", "Jumlah lembar", "Confidence"], label="Rincian",
                                 interactive=False, wrap=True, column_widths=["25%", "25%", "50%"],
                                 show_search="none", elem_id="details-table")
    run.click(detect, [image, model, confidence, iou], [output, table, total])


if __name__ == "__main__":
    demo.launch()
