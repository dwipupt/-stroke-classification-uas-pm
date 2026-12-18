# Klasifikasi Risiko Stroke Berbasis Faktor Demografi dan Klinis Menggunakan Decision Tree

Project UAS Individu - Pembelajaran Mesin (UHN I Gusti Bagus Sugriwa Denpasar)
Nama: [ISI NAMA] | NIM: [ISI NIM] | Kelas: [ISI KELAS]

Melanjutkan Project UTS: masalah, dataset, target, dan algoritma utama (Decision Tree) sama.

## Data
- Sumber: Stroke Prediction Dataset (fedesoriano), Kaggle
  https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset
- Lisensi: [ISI sesuai halaman Kaggle]
- Berkas yang dipakai: `healthcare-dataset-stroke-data.csv` (letakkan di folder yang sama dengan `train_uas.py`)
- Data hasil olahan UTS (opsional, untuk rujukan): [ISI tautan train_stroke.csv / test_stroke.csv]

## Cara menjalankan
```bash
pip install -r requirements.txt
python train_uas.py --data healthcare-dataset-stroke-data.csv
python predict_baru.py          # contoh memakai model tersimpan pada data baru
```

## Isi repositori
| Berkas | Fungsi |
|---|---|
| `train_uas.py` | Pembersihan, split, pipeline preprocessing, tuning, evaluasi, contoh prediksi, simpan model |
| `predict_baru.py` | Memuat model tersimpan dan memprediksi data baru |
| `requirements.txt` | Dependensi |
| `models/stroke_dt_pipeline.joblib` | Model utama + preprocessing dalam satu pipeline |
| `models/stroke_lr_pipeline.joblib` | Model pembanding (Logistic Regression) |
| `outputs/` | Grafik, tabel hasil, contoh prediksi, konfigurasi dan hasil (JSON) |
| `[NIM]_Nama_UAS.pptx` | Slide presentasi |

## Konfigurasi
- Seed: 42 (split dan validasi silang)
- Split: 80% train, 20% test, `stratify=y` (identik dengan UTS)
- Validasi silang: StratifiedKFold 5 lipatan, hanya pada data train
- Tuning: GridSearchCV, skor F1 kelas stroke
- Imputasi (median bmi), one-hot encoding, dan scaling (khusus Logistic Regression) di-fit hanya pada train di dalam pipeline

## Perbaikan preprocessing dari UTS
| Perubahan | Alasan |
|---|---|
| Preprocessing dipindah ke `sklearn.Pipeline` + `ColumnTransformer` | Agar imputasi dan encoding otomatis di-fit hanya pada train dan dapat disimpan bersama model untuk data baru |
| `OneHotEncoder(handle_unknown="ignore")` | Kategori baru pada data baru tidak membuat error |
| [ISI perubahan lain jika ada] | [ISI] |

## Hasil
[ISI tabel hasil dari `outputs/perbandingan_model.csv`]

## Penggunaan AI
[ISI: bagian mana yang dibantu AI dan bagaimana Anda memverifikasinya, misalnya menjalankan kode sendiri dan mencocokkan output.]

## Catatan
Model ini untuk pembelajaran, bukan alat diagnosis medis.
