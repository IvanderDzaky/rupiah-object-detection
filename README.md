# Analisis Deteksi Nominal Uang Kertas Rupiah

Repositori: https://github.com/IvanderDzaky/rupiah-object-detection

Pipeline komparatif `yolov8s.pt`, `yolo11s.pt`, dan `rtdetr-l.pt` untuk artikel ilmiah **“Analisis Komparatif Arsitektur YOLOv8, YOLOv11, dan RT-DETR untuk Deteksi Nominal Uang Kertas Rupiah Secara Real-Time”**. Dataset Roboflow: `ivander-dzaky/rupiah-detection-dghwm`, versi 3.

## Clone & instalasi lokal

Python 3.10/3.11 direkomendasikan. Clone repo dan masuk ke folder proyek:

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

## Pasca-training: benchmark & analisis error

Setelah ketiga model selesai dilatih dan setiap `best.pt` tersedia, jalankan dari root repo:

```bash
python src/benchmark_speed.py
python src/analyze_errors.py --model yolov8s
python src/analyze_errors.py --model yolo11s
python src/analyze_errors.py --model rtdetr-l
```

Benchmark mengukur latensi/FPS batch 1 dan menulis tabel ke `results/tables/`. Analisis kualitatif menyimpan contoh success/failure (false positive, false negative, salah kelas) ke `results/qualitative/<model>/`.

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

Buka URL lokal yang ditampilkan Gradio. Demo menerima upload gambar atau webcam, menyediakan pilihan model serta confidence/IoU threshold, lalu menampilkan bounding box, label, confidence, jumlah per nominal, dan total Rupiah. Jika bobot belum tersedia, UI menampilkan pesan dan path checkpoint yang dibutuhkan.

## Progress & reproduksibilitas

- Hasil lokal yang tersimpan saat ini adalah **dry-run 1 epoch di CPU**, bukan baseline training penuh. Ringkasan ada di `results/tables/evaluation_summary.md`.
- Tahap eksperimen berikutnya adalah full training 100 epoch dan evaluasi test untuk ketiga model dengan split, anotasi, dan konfigurasi sama.
- Konfigurasi membekukan seed, resolusi 640, augmentasi, epoch, batch, optimizer, dan evaluasi test. Ultralytics mengelola detail arsitektur bawaan. Catat GPU, driver/CUDA, Python/OS, versi dataset, dan kondisi runtime untuk laporan.

## Atribusi & Lisensi

- **Dataset:** Rupiah Detection, Roboflow `ivander-dzaky/rupiah-detection-dghwm`, versi 3. Sumber/ketentuan: [Roboflow Universe](https://universe.roboflow.com/ivander-dzaky/rupiah-detection-dghwm). Ikuti lisensi dan ketentuan pemilik dataset saat redistribusi/publikasi; metadata ekspor ada di `data/README.roboflow.txt`.
- **Model:** YOLOv8, YOLO11, dan RT-DETR dijalankan melalui [Ultralytics](https://github.com/ultralytics/ultralytics), berlisensi **AGPL-3.0**. Model/checkpoint pretrained tunduk pada lisensi dan ketentuan Ultralytics yang berlaku; atribusikan Ultralytics di laporan dan aplikasi.
- Kode proyek ini tidak menyatakan kepemilikan atas dataset, model, atau bobot pretrained pihak ketiga.
