"""Interactive Gradio demo for Rupiah banknote detection."""
import csv
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import gradio as gr
import numpy as np
from PIL import Image, UnidentifiedImageError
from ultralytics import RTDETR, YOLO

ROOT = Path(__file__).resolve().parent
MODELS = ("yolov8s", "yolo11s", "rtdetr-l")
DENOMINATIONS = (1000, 2000, 5000, 10000, 20000, 50000, 100000)
_model_cache = None


def get_model(model_name, model_path):
    """Keep only the currently selected model in memory."""
    global _model_cache
    key = (model_name, str(model_path))
    if _model_cache is None or _model_cache[0] != key:
        model_class = RTDETR if model_name == "rtdetr-l" else YOLO
        _model_cache = (key, model_class(str(model_path)))
    return _model_cache[1]


def _rows_to_counts(rows):
    if hasattr(rows, "values"):
        rows = rows.values.tolist()
    elif isinstance(rows, np.ndarray):
        rows = rows.tolist()
    counts = {nominal: 0 for nominal in DENOMINATIONS}
    for row in rows or []:
        if not isinstance(row, (list, tuple)) or len(row) < 2:
            raise ValueError("Tabel rekap tidak memiliki kolom jumlah lembar yang lengkap.")
        try:
            nominal = int(row[0])
            raw_count = row[1]
            if isinstance(raw_count, bool) or raw_count is None or str(raw_count).strip() == "":
                raise ValueError
            count = int(raw_count)
            if float(raw_count) != count or count < 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            raise ValueError("Jumlah Lembar harus bilangan bulat >= 0; nilai kosong, negatif, desimal, atau teks ditolak.")
        if nominal not in counts:
            raise ValueError(f"Pecahan Rp{nominal:,} tidak dikenal.".replace(",", "."))
        counts[nominal] = count
    return counts


def make_rows(counts):
    return [[nominal, int(counts.get(nominal, 0)), nominal * int(counts.get(nominal, 0))]
            for nominal in DENOMINATIONS]


def add_to_session(rows, session):
    try:
        counts = _rows_to_counts(rows)
    except ValueError as exc:
        return session, make_rows(session), _format_rupiah(sum(k * v for k, v in session.items())), str(exc)
    updated = {nominal: int(session.get(nominal, 0)) + counts[nominal] for nominal in DENOMINATIONS}
    total = sum(nominal * count for nominal, count in updated.items())
    return updated, make_rows(updated), _format_rupiah(total), "Rekap deteksi ditambahkan ke rekap kumulatif."


def _format_rupiah(amount):
    return f"Rp {amount:,}".replace(",", ".")


def calculate_change(paid, session):
    if paid is None or str(paid).strip() == "":
        return "Masukkan target atau nominal pembanding (Rp)."
    try:
        value = int(paid)
        if isinstance(paid, bool) or float(paid) != value or value < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        return "Target/nilai pembanding harus bilangan bulat >= 0."
    total = sum(nominal * int(session.get(nominal, 0)) for nominal in DENOMINATIONS)
    if value < total:
        return f"Selisih kurang {_format_rupiah(total - value)}."
    if value == total:
        return "Selisih pas (Rp 0)."
    return f"Selisih lebih {_format_rupiah(value - total)}."


def export_csv(session):
    total = sum(nominal * int(session.get(nominal, 0)) for nominal in DENOMINATIONS)
    with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", suffix=".csv", delete=False) as file:
        writer = csv.writer(file)
        writer.writerow(["Timestamp", "Pecahan (Rp)", "Jumlah Lembar", "Subtotal (Rp)", "Total (Rp)"])
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        for nominal in DENOMINATIONS:
            writer.writerow([timestamp, nominal, int(session.get(nominal, 0)), nominal * int(session.get(nominal, 0)), total])
        return file.name


def history_status():
    path = ROOT / "logs" / "rekap_history.csv"
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            count = max(0, sum(1 for _ in csv.reader(file)) - 1)
    except FileNotFoundError:
        count = 0
    except OSError:
        return "Riwayat lokal belum dapat dibaca."
    return f"{count} catatan tersimpan — logs/rekap_history.csv"


def save_rekap(session):
    counts = {nominal: int(session.get(nominal, 0)) for nominal in DENOMINATIONS}
    total = sum(nominal * count for nominal, count in counts.items())
    if total <= 0:
        return "Rekap kosong; tidak ada yang disimpan. " + history_status()

    path = ROOT / "logs" / "rekap_history.csv"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        new_file = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file)
            if new_file:
                writer.writerow(["Timestamp", *[f"jumlah_{n}" for n in DENOMINATIONS], "total_rp"])
            writer.writerow([datetime.now().astimezone().isoformat(timespec="seconds"),
                             *[counts[n] for n in DENOMINATIONS], total])
    except OSError:
        return "Gagal menyimpan riwayat lokal. Rekap tetap ada di layar. " + history_status()
    return "Rekap berhasil disimpan. " + history_status()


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
        detector = get_model(model_name, weights)
        result = detector.predict(rgb, conf=confidence, iou=iou, verbose=False)[0]
        annotated = Image.fromarray(result.plot()[:, :, ::-1])
        names = detector.names
        counts = {str(names[i]): [] for i in range(len(names))}
        detection_count = 0
        if result.boxes is not None:
            for box in result.boxes:
                class_id = int(box.cls.item())
                label = str(names[class_id])
                score = float(box.conf.item())
                counts.setdefault(label, []).append(score)
                detection_count += 1
        denom_counts = {int(label): len(scores) for label, scores in counts.items() if label.isdigit() and int(label) in DENOMINATIONS}
        denom_counts = {nominal: denom_counts.get(nominal, 0) for nominal in DENOMINATIONS}
        # Keep unknown class labels from breaking nominal ordering; only supported Rupiah classes enter the rekap table.
        latest_total = sum(nominal * count for nominal, count in denom_counts.items())
        table = make_rows(denom_counts)
        message = (f"Terdeteksi {detection_count} lembar. Total nominal: {_format_rupiah(latest_total)}"
                   if detection_count else "Tidak ada uang terdeteksi. Coba turunkan confidence threshold atau gunakan gambar lebih jelas.")
        return annotated, table, message
    except Exception as exc:
        return rgb, [], f"Deteksi gagal: {exc}"


with gr.Blocks(
    title="Prototipe Deteksi & Pencatatan Uang Rupiah",
    theme=gr.themes.Base(primary_hue="teal", secondary_hue="slate", neutral_hue="slate").set(
        body_background_fill="#0b1120", body_background_fill_dark="#0b1120",
        body_text_color="#e2e8f0", body_text_color_dark="#e2e8f0",
        background_fill_primary="#111827", background_fill_primary_dark="#111827",
        background_fill_secondary="#0f172a", background_fill_secondary_dark="#0f172a",
        block_background_fill="#111827", block_background_fill_dark="#111827",
        block_border_color="#1f2937", block_border_color_dark="#1f2937",
        block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_title_border_width="0px", block_label_border_width="0px",
        block_title_text_color="#cbd5e1", block_title_text_color_dark="#cbd5e1",
        block_label_text_color="#cbd5e1", block_label_text_color_dark="#cbd5e1",
        input_background_fill="#0f172a", input_background_fill_dark="#0f172a",
        input_border_color="#273449", input_border_color_dark="#273449",
        button_primary_background_fill="#0d9488", button_primary_background_fill_dark="#0d9488",
        button_primary_background_fill_hover="#0f766e", button_primary_background_fill_hover_dark="#0f766e",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
    ),
    css="""
    :root {--app-accent:#0d9488; --app-ink:#f8fafc; --app-muted:#94a3b8; --app-border:#1f2937;}
    body, .gradio-container {background:#0b1120 !important; color:#e2e8f0 !important;}
    .gradio-container {width:100% !important; max-width:1320px !important; margin:0 auto !important; padding:24px 32px 40px !important; box-sizing:border-box;}
    .gradio-container .block, .gradio-container .form, .gradio-container .tabs, .gradio-container .tabitem {border-radius:12px !important;}
    .gradio-container .block {border-color:var(--app-border) !important;}
    .gradio-container .html-container, .gradio-container .html-container .wrap {background:transparent !important; border:none !important; padding:0 !important; box-shadow:none !important;}
    #hero-card, #history-chip {background:transparent !important; border:none !important; padding:0 !important; box-shadow:none !important;}
    #hero-card {margin:0 0 18px !important;}
    #hero-card h1 {color:#f8fafc !important; font-size:clamp(1.45rem,2.5vw,2rem); line-height:1.25; margin:0 0 6px;}
    #hero-card p {color:#94a3b8 !important; margin:0; line-height:1.55;}
    #history-chip .history-chip {display:inline-block; margin:8px 0 0; padding:4px 9px; border-radius:999px; background:#0f172a; color:#e2e8f0; border:1px solid #334155; font-size:.78rem; font-weight:500;}
    span[data-testid="block-info"], label > span, .label-wrap {background:transparent !important; border:none !important; padding:0 !important; color:#cbd5e1 !important; font-weight:500 !important; font-size:.85rem !important;}
    .gradio-container label {background:transparent !important; color:#cbd5e1 !important; font-weight:500 !important;}
    #workspace, #workspace > .form {gap:18px !important;}
    #settings-card {padding:14px 16px 16px; border-radius:12px; background:#111827 !important; border:1px solid #273449 !important;}
    #settings-card .block {background:transparent !important; border:0 !important; box-shadow:none !important;}
    #threshold-row {display:flex !important; gap:14px !important; align-items:flex-end !important;}
    #threshold-row > div {min-width:0 !important; flex:1 1 0 !important;}
    #threshold-row .slider-container, #threshold-row .wrap {min-width:0 !important;}
    #threshold-row label {white-space:nowrap !important; font-size:.78rem !important;}
    #threshold-row input[type="number"] {width:4.25rem !important; min-width:4.25rem !important; text-align:right !important;}
    #detect-button, #action-row button.primary {min-height:44px; font-weight:650; color:#fff !important; background:#0d9488 !important; border-color:#0d9488 !important;}
    #detect-button:hover, #action-row button.primary:hover {background:#0f766e !important; border-color:#0f766e !important;}
    .total-card, .total-card > .wrap {height:auto !important; min-height:0 !important; flex-grow:0 !important;}
    .total-card input {font-size:1.4rem !important; font-weight:700 !important; font-variant-numeric:tabular-nums; color:#f8fafc !important;}
    .summary-card input {font-variant-numeric:tabular-nums; font-size:1.15rem !important; font-weight:650 !important;}
    .compact-output textarea, .compact-output input {overflow-y:hidden !important; resize:none !important;}
    #details-table, #details-table .table-wrap, #session-table, #session-table .table-wrap {width:100% !important; max-width:100% !important; overflow-x:hidden !important;}
    #details-table table, #session-table table {table-layout:fixed !important; width:100% !important;}
    #details-table th, #details-table td, #session-table th, #session-table td {white-space:normal !important; overflow-wrap:anywhere;}
    #action-row {align-items:flex-end !important; gap:14px !important;}
    #action-row button {height:42px !important; min-height:42px !important; margin:0 0 1px !important;}
    #history-actions {gap:12px !important;}
    .input-tip {margin:7px 2px 0; color:#94a3b8; font-size:.78rem; line-height:1.45;}
    @media (max-width:760px) {.gradio-container {padding:14px 14px 28px !important;} }
    """,
) as demo:
    session_state = gr.State({nominal: 0 for nominal in DENOMINATIONS})
    gr.HTML("""<header id="hero-card"><h1>Prototipe Deteksi &amp; Pencatatan Uang Rupiah</h1>
<p>Simulasi <i>vision engine</i> lokal di CPU untuk audit dan rekap kas — bukan validasi keaslian uang.</p></header>""")
    history_status_box = gr.HTML(f"<span class='history-chip'>Riwayat lokal · {history_status().split(' — ')[0]} · logs/rekap_history.csv</span>", elem_id="history-chip")
    with gr.Row(equal_height=True, elem_id="workspace"):
        with gr.Column(scale=1, min_width=360):
            image = gr.Image(label="Gambar Input", sources=["upload", "webcam"], type="pil", height=340)
            gr.Markdown("*Tips: foto per kloter kecil dan sebar uang di permukaan datar agar tidak saling menumpuk (occlusion); koreksi manual tetap tersedia di tabel.*", elem_classes=["input-tip"])
            with gr.Group(elem_id="settings-card"):
                model = gr.Dropdown(MODELS, value=MODELS[0], label="Model")
                with gr.Row(elem_id="threshold-row"):
                    with gr.Column(scale=1, min_width=130):
                        confidence = gr.Slider(0.05, 0.95, value=0.25, step=0.05, label="Confidence threshold")
                    with gr.Column(scale=1, min_width=130):
                        iou = gr.Slider(0.1, 0.9, value=0.7, step=0.05, label="IoU threshold")
            run = gr.Button("Deteksi Uang", variant="primary", elem_id="detect-button")
        with gr.Column(scale=1, min_width=360):
            output = gr.Image(label="Bukti Visual (Hasil Anotasi)", height=340)
            total = gr.Textbox(label="Total Deteksi Terbaru", interactive=False, lines=1, max_lines=1,
                               elem_classes=["total-card", "summary-card", "compact-output"])

    with gr.Tabs():
        with gr.Tab("Rekap Deteksi & Koreksi"):
            table = gr.Dataframe(headers=["Pecahan (Rp)", "Jumlah Lembar", "Subtotal (Rp)"], label="Rekap Deteksi (jumlah dapat dikoreksi manual)",
                                 datatype=["number", "number", "number"], interactive=True, wrap=True, column_widths=["30%", "30%", "40%"],
                                 static_columns=[0, 2], show_search="none", elem_id="details-table", max_height=360)
            with gr.Row(elem_id="action-row"):
                filter_denom = gr.Dropdown(["Semua", *[str(x) for x in DENOMINATIONS]], value="Semua", label="Cek pecahan tertentu", scale=1)
                quick_check = gr.Textbox(label="Jumlah & subtotal pecahan", interactive=False, lines=1, max_lines=1,
                                         elem_classes=["compact-output"], scale=1)
                add_button = gr.Button("Tambahkan ke Rekap", variant="primary", scale=1)
        with gr.Tab("Rekap Kumulatif & Riwayat"):
            with gr.Row(equal_height=True):
                session_total = gr.Textbox(label="Total Rekap", value="Rp 0", interactive=False, lines=1, max_lines=2,
                                           elem_classes=["summary-card", "compact-output"], scale=1)
                session_status = gr.Textbox(label="Status Rekap", interactive=False, lines=1, max_lines=2,
                                            elem_classes=["compact-output"], scale=2)
            session_table = gr.Dataframe(headers=["Pecahan (Rp)", "Jumlah Lembar", "Subtotal (Rp)"], label="Rekap Kumulatif",
                                         datatype=["number", "number", "number"], interactive=False, value=make_rows({}),
                                         show_search="none", elem_id="session-table", max_height=360)
            with gr.Row(elem_id="history-actions"):
                save_history = gr.Button("Simpan Rekap ke Riwayat", variant="primary", scale=1)
                download = gr.DownloadButton("Ekspor Rekap CSV", interactive=True, scale=1)
                reset_button = gr.Button("Reset Rekap", variant="secondary", scale=1)
            with gr.Accordion("Bandingkan dengan Target Setoran", open=False):
                with gr.Row():
                    paid = gr.Number(label="Target Setoran (Rp)", precision=0, scale=2)
                    change_button = gr.Button("Bandingkan Target", scale=1)
                    change = gr.Textbox(label="Selisih", interactive=False, lines=1, max_lines=1,
                                        elem_classes=["compact-output"], scale=2)

    def quick_summary(rows, selected):
        try:
            counts = _rows_to_counts(rows)
        except ValueError as exc:
            return str(exc)
        selected_nominals = DENOMINATIONS if selected == "Semua" else (int(selected),)
        count = sum(counts[n] for n in selected_nominals)
        subtotal = sum(n * counts[n] for n in selected_nominals)
        return f"{count} lembar — subtotal {_format_rupiah(subtotal)}"

    def reset_session():
        empty = {nominal: 0 for nominal in DENOMINATIONS}
        return empty, make_rows(empty), "Rp 0", "Rekap direset.", None, ""

    run.click(detect, [image, model, confidence, iou], [output, table, total])
    filter_denom.change(quick_summary, [table, filter_denom], quick_check)
    table.change(quick_summary, [table, filter_denom], quick_check)
    add_button.click(add_to_session, [table, session_state], [session_state, session_table, session_total, session_status])
    change_button.click(calculate_change, [paid, session_state], change)
    reset_button.click(reset_session, outputs=[session_state, session_table, session_total, session_status, paid, change])
    download.click(export_csv, session_state, download)
    save_history.click(save_rekap, session_state, history_status_box)
    demo.load(lambda: f"<span class='history-chip'>Riwayat lokal · {history_status().split(' — ')[0]} · logs/rekap_history.csv</span>", outputs=history_status_box)


if __name__ == "__main__":
    demo.launch()
