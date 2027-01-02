# Prototipe Deteksi & Pencatatan Uang Rupiah

Repositori: https://github.com/IvanderDzaky/rupiah-object-detection

Proyek ini merupakan prototipe alat bantu rekap dan dokumentasi uang tunai: deteksi tujuh kelas uang kertas Rupiah (`1000`, `2000`, `5000`, `10000`, `20000`, `50000`, dan `100000`), koreksi jumlah manual, rekap kumulatif, dan pencatatan lokal. Demo mensimulasikan vision engine lokal di CPU untuk audit kas, kotak amal, atau setoran; bukan klaim lebih cepat dari hitung manual untuk beberapa lembar dan bukan validasi keaslian uang.

Pipeline ini mendukung artikel ilmiah **“Analisis Komparatif Arsitektur YOLOv8, YOLOv11, dan RT-DETR untuk Deteksi Nominal Uang Kertas Rupiah Secara Real-Time”**. Dataset berasal dari Roboflow workspace `ivander-dzaky`, project `rupiah-detection-dghwm`, versi 3 (sesuai `configs/experiment.yaml`).

## Pengguna, masalah & pembeda

Prototipe ini mengeksplorasi pencatatan uang tunai untuk audit/rekap kas organisasi, kotak amal, atau setoran, sekaligus mengevaluasi efisiensi model di CPU sebagai fondasi sistem otomatis. Situasi nyata dapat melibatkan uang dengan posisi miring, saling menutupi sebagian, atau desain emisi berbeda; detektor membantu melokalisasi tiap lembar dan mengenali nominalnya dalam satu frame.

Berbeda dari skrip deteksi dasar yang hanya mengembalikan kotak objek, demo Gradio menghitung jumlah lembar per nominal dan total Rupiah, menangani input gambar tidak valid, serta menyediakan perbandingan model `yolov8s`, `yolo11s`, dan `rtdetr-l` (YOLO berbasis CNN dan RT-DETR berbasis Transformer).

## Clone & instalasi lokal

Python 3.10/3.11 direkomendasikan untuk instalasi umum. Training dijalankan di Google Colab dengan Tesla T4; benchmark dan demo lokal dijalankan di Python 3.13.17 dengan `gradio==5.49.1`. Clone repo dan masuk ke folder proyek:

```bash
git clone https://github.com/IvanderDzaky/rupiah-object-detection.git
cd rupiah-object-detection
```

Buat dan aktifkan virtual environment sesuai OS, lalu instal dependency:

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Pasang build PyTorch yang sesuai perangkat keras sebelum requirements bila diperlukan. `requirements.txt` adalah baseline dependency proyek.

## Dataset

Dataset Roboflow **versi 3** (1.946 file gambar dan label) sudah ter-track di Git pada `data/rupiah-detection-dghwm/`. Setelah clone, dataset siap dipakai dan **tidak perlu diunduh ulang**.

Unduh ulang hanya jika folder dataset lokal hilang/rusak. Fallback ini membutuhkan API key Roboflow: salin `.env.example` menjadi `.env`, isi `ROBOFLOW_API_KEY`, lalu jalankan dari root repo:

```bash
python src/download_dataset.py --version 3
```

Ekspor dataset berisi 972 gambar dalam format anotasi YOLOv8. Roboflow menerapkan auto-orientasi (menghapus orientasi EXIF) dan resize ke 640×640 dengan metode stretch; tidak ada augmentasi pada ekspor. Augmentasi training dikonfigurasi terpisah di `configs/experiment.yaml`. Evaluasi memakai split `test`; jangan gunakan split test untuk tuning hyperparameter.

Jika dataset tidak tersedia, unduh/validasi ulang dengan `python src/download_dataset.py --version 3` setelah mengisi `ROBOFLOW_API_KEY` pada `.env`. Dataset harus ditempatkan di `data/rupiah-detection-dghwm/` dengan `data.yaml` dan folder split `train/`, `valid/`, serta `test/` berisi `images/` dan `labels/`.

## Training 100 epoch (Google Colab T4 — direkomendasikan)

1. Buka `notebooks/train_colab.ipynb` di Google Colab.
2. Pilih **Runtime → Change runtime type → T4 GPU**.
3. Jalankan sel notebook berurutan: clone repo, instal `requirements.txt`, lalu mount Google Drive saat diminta. Notebook mengarahkan folder `runs/` dan `results/` ke Drive untuk backup checkpoint dan hasil.
4. Jalankan training satu per satu. Notebook menyediakan perintah ini; jalankan juga langsung dari root repo bila diperlukan:

   ```bash
   python src/train_and_eval.py --model yolov8s
   python src/train_and_eval.py --model yolo11s
   python src/train_and_eval.py --model rtdetr-l
   ```

   `configs/experiment.yaml` menetapkan 100 epoch. Tunggu satu model selesai (termasuk evaluasi test) sebelum memulai model berikutnya.
5. Jika sesi Colab terputus, pastikan `runs/<model>/weights/last.pt` masih ada di runtime atau pulihkan folder `runs/<model>/` dari Google Drive ke root repo. Lanjutkan model yang sama dengan `--resume`, misalnya:

   ```bash
   python src/train_and_eval.py --model yolov8s --resume
   ```

   Ganti `yolov8s` dengan `yolo11s` atau `rtdetr-l` sesuai checkpoint yang dipulihkan.

Untuk training lokal, aktifkan venv, pastikan dataset tersedia, lalu jalankan tiga perintah training yang sama dari root repo. GPU lokal dipilih otomatis; training CPU sangat lambat.

Training setiap model di atas sekaligus menjalankan evaluasi pada split `test`; metrik evaluasi ditulis ke `results/tables/evaluation_summary.csv` dan `.md`. Opsi `--dry-run` membatasi training menjadi satu epoch, sedangkan `--resume` melanjutkan dari `runs/<model>/weights/last.pt`.

## Analisis dataset, benchmark & error

Jalankan analisis distribusi kelas/geometri sebelum atau sesudah training:

```bash
python src/eda.py
```

Setelah bobot model tersedia, jalankan benchmark dan analisis kualitatif dari root repo:

```bash
python src/benchmark_speed.py
python src/analyze_errors.py --model yolov8s
python src/analyze_errors.py --model yolo11s
python src/analyze_errors.py --model rtdetr-l
python src/visualize_results.py
```

Benchmark mengukur latensi/FPS batch 1 dan menulis tabel ke `results/tables/`. `src/analyze_errors.py` menyimpan gambar contoh success/failure (false positive, false negative, salah kelas) ke `results/qualitative/<model>/`; folder `results/qualitative/` di-ignore oleh Git karena isinya hasil generasi.

## Menjalankan demo interaktif

Ambil `runs/` dari Google Drive, atau unduh ZIP hasil dari notebook Colab lalu ekstrak folder `runs/` ke root repo lokal. Pastikan bobot berada pada path berikut untuk setiap model yang ingin digunakan:

```text
runs/yolov8s/weights/best.pt
runs/yolo11s/weights/best.pt
runs/rtdetr-l/weights/best.pt
```

Jalankan dari root repo setelah dependency terpasang:

```bash
python app.py
```

Buka URL lokal yang ditampilkan Gradio. Demo menerima upload gambar atau webcam, menyediakan pilihan model serta confidence/IoU threshold, lalu menampilkan bounding box, label, confidence, jumlah per nominal, dan total Rupiah. Jumlah dapat dikoreksi manual, ditambahkan ke rekap kumulatif, lalu disimpan eksplisit sebagai satu catatan bertimestamp lokal di `logs/rekap_history.csv`; folder dibuat otomatis. Tombol ekspor menghasilkan snapshot CSV bertimestamp untuk rekap saat ini. Riwayat lokal bertahan setelah halaman di-refresh, tetapi tidak disinkronkan ke perangkat lain. Jika bobot belum tersedia, UI menampilkan pesan dan path checkpoint yang dibutuhkan. Hasil deteksi hanya alat bantu hitung nominal, bukan validasi keaslian uang.

## Future Work

- Integrasi perangkat IoT fisik seperti ESP32-CAM dan sensor trigger.
- Penerimaan otomatis gambar melalui folder watcher atau HTTP receiver lokal.
- Notifikasi ringkasan rekap melalui Telegram bot atau webhook.
- Persistensi/ekspor multi-perangkat dan evaluasi alur end-to-end pada sistem smart cash box.

## Status hasil & reproduksibilitas

### Lingkungan eksperimen

- **Training:** Google Colab dengan Tesla T4 GPU; konfigurasi menetapkan Ultralytics `8.3.40`, PyTorch CUDA, 100 epoch, batch 16, `imgsz=640`, dan seed 42. `rtdetr-l` berhenti lebih awal pada epoch 80; checkpoint terbaiknya berasal dari epoch 50.
- **Benchmark CPU lokal dan demo Gradio:** dijalankan di Windows dalam Python virtual environment, pada input 640×640. Angka benchmark CPU batch 1 tercantum di bawah.
- Folder `runs/` dan checkpoint `best.pt` diabaikan Git karena ukuran berkas. Demo mencari bobot tepat di `runs/yolov8s/weights/best.pt`, `runs/yolo11s/weights/best.pt`, dan `runs/rtdetr-l/weights/best.pt`. Bobot terlatih didistribusikan terpisah (misalnya melalui Google Drive saat pengumpulan); training dapat direproduksi dengan `src/train_and_eval.py` dan perintah di atas.

- Evaluasi test terbaru memakai checkpoint `best.pt`, split `test`, `conf=0.001`, `iou=0.7`, dan `imgsz=640` (97 gambar). Hasil tersimpan di `results/tables/evaluation_summary.csv` dan `.md`.

| Model | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| `yolov8s` | 0.956275 | 0.882168 | 0.964129 | 0.932898 |
| `yolo11s` | 0.930544 | 0.907297 | 0.949846 | 0.926598 |
| `rtdetr-l` | 0.960424 | 0.857141 | 0.921260 | 0.882641 |

Benchmark CPU batch 1, input 640×640 (hasil lengkap ada di `results/tables/speed_benchmark.csv`):

| Model | Latensi (ms/gambar) | FPS | Parameter (juta) | Bobot (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `yolov8s` | 148.792 | 6.721 | 11.128 | 21.485 |
| `yolo11s` | 146.255 | 6.837 | 9.416 | 18.299 |
| `rtdetr-l` | 571.467 | 1.750 | 31.998 | 63.102 |

- Konfigurasi membekukan seed, resolusi 640, augmentasi, epoch, batch, optimizer, dan evaluasi test. Ultralytics mengelola detail arsitektur bawaan. Catat GPU, driver/CUDA, Python/OS, versi dataset, dan kondisi runtime untuk laporan.

## Atribusi & Lisensi

- **Dataset:** Rupiah Detection, Roboflow workspace `ivander-dzaky`, project `rupiah-detection-dghwm`, versi 3 (tercantum di `configs/experiment.yaml`). Sumber/ketentuan: [Roboflow Universe](https://universe.roboflow.com/ivander-dzaky/rupiah-detection-dghwm). Ikuti lisensi dan ketentuan pemilik dataset saat redistribusi/publikasi; metadata ekspor ada di `data/README.roboflow.txt`.
- **Model:** YOLOv8, YOLO11, dan RT-DETR dijalankan melalui [Ultralytics](https://github.com/ultralytics/ultralytics), berlisensi **AGPL-3.0**. Model/checkpoint pretrained tunduk pada lisensi dan ketentuan Ultralytics yang berlaku; atribusikan Ultralytics di laporan dan aplikasi.
- Kode proyek ini tidak menyatakan kepemilikan atas dataset, model, atau bobot pretrained pihak ketiga.
