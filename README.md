# Analisis Deteksi Nominal Uang Kertas Rupiah

Pipeline komparatif `yolov8s.pt`, `yolo11s.pt`, dan `rtdetr-l.pt` untuk artikel ilmiah **“Analisis Komparatif Arsitektur YOLOv8, YOLOv11, dan RT-DETR untuk Deteksi Nominal Uang Kertas Rupiah Secara Real-Time”**. Dataset Roboflow: `rizkynindra-wsxpl/rupiah-detection`.

## Reproduksibilitas

Pilih versi dataset Roboflow secara eksplisit di `configs/experiment.yaml` (`dataset.version`) atau teruskan `--version N`. Split, anotasi, dan versi dataset harus sama pada seluruh perbandingan. Default eksperimen membekukan seed, resolusi 640, augmentasi, jumlah epoch, batch, optimizer, dan evaluasi test. Ultralytics tetap mengelola detail arsitektur bawaan masing-masing model; log konfigurasi disimpan pada `runs/`. Untuk laporan publikasi catat GPU, versi driver/CUDA, versi Python/OS, versi dataset, dan kondisi benchmark.

## Instalasi lokal

Python 3.10/3.11 direkomendasikan. Pasang build PyTorch yang sesuai perangkat keras sebelum requirements bila perlu; versi pin PyTorch di bawah adalah baseline.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Isi ROBOFLOW_API_KEY pada .env (jangan commit .env)
```

Pastikan versi Roboflow tersedia untuk API key. Kemudian:

```bash
python src/download_dataset.py --version 1
python src/eda.py
python src/train_and_eval.py
python src/benchmark_speed.py
python src/visualize_results.py
```

Ubah `--version 1` menjadi versi dataset yang dipakai. Evaluasi memakai `test`; jangan gunakan split test untuk tuning hyperparameter.

## Google Colab

Unggah/clone repositori, aktifkan **Runtime → Change runtime type → T4 GPU**, lalu jalankan:

```python
%cd /content/rupiah-object-detection
!pip install -r requirements.txt
from getpass import getpass
import os
os.environ["ROBOFLOW_API_KEY"] = getpass("Roboflow API key: ")
!python src/download_dataset.py --version 1
!python src/eda.py
!python src/train_and_eval.py
!python src/benchmark_speed.py
!python src/visualize_results.py
```

Colab runtime bersifat sementara: salin `runs/` dan `results/` ke Google Drive sebelum runtime berakhir. GPU lokal otomatis dipilih; tanpa CUDA skrip melatih dan mengevaluasi pada CPU (lambat). Atur `train.device` atau `benchmark.device` ke indeks GPU, `cpu`, atau `auto`.

## Skrip

- `download_dataset.py`: unduh format YOLOv8, validasi `data.yaml`, split, dan urutan 7 kelas.
- `eda.py`: CSV distribusi kelas/statistik bbox dan grafik 300 DPI.
- `train_and_eval.py`: latih model berurutan, uji pada test, simpan metrik CSV/Markdown.
- `benchmark_speed.py`: latensi warmed-up batch 1, FPS, parameter, ukuran checkpoint. Pengukuran mencakup overhead `model.predict` Ultralytics; laporkan perangkat dan kondisi runtime.
- `visualize_results.py`: grafik mAP/FPS serta grid prediksi opsional.
- `infer_custom.py`: prediksi foto smartphone di `data/custom_test/`.

Contoh foto mandiri dan visualisasi grid:

```bash
python src/infer_custom.py --model all
python src/visualize_results.py
python src/visualize_results.py --images data/custom_test/uji1.jpg data/custom_test/uji2.jpg
```

Bobot terbaik ada di `runs/<nama-model>/weights/best.pt`; hasil, tabel, serta grafik berada di `runs/` dan `results/`. Catat perubahan konfigurasi sebelum membandingkan hasil. Pastikan lisensi dataset, izin penggunaan foto, dan sitasi Roboflow sesuai ketentuan publikasi.
