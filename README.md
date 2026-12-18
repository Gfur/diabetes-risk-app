# Aplikasi Prediksi Risiko Diabetes

Projek akhir mata kuliah Sistem Cerdas: prediksi risiko diabetes berdasarkan 8 parameter medis pasien menggunakan supervised learning (klasifikasi biner) dengan scikit-learn. Tersedia dalam bentuk **Jupyter Notebook** (`diabetes_risk_app.ipynb`) dan aplikasi web Streamlit.

## Fitur

- Input 8 parameter pasien berbahasa Indonesia (dengan satuan).
- Hasil prediksi positif/negatif beserta probabilitas.
- Penjelasan faktor risiko terbesar (feature importance).
- Metrik kualitas model: akurasi, precision, recall, ROC AUC, confusion matrix, dan perbandingan cross-validation.

## Dataset

File `diabetes_dataset.csv` (768 baris, 9 kolom):

- Fitur: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- Target: `Outcome` (1 = diabetes, 0 = tidak)
- Distribusi kelas: 500 negatif, 268 positif (tidak seimbang)

Nilai `0` pada `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` adalah **data hilang**, bukan nol sungguhan. Pipeline training menggantinya dengan missing value lalu mengimputasi median kolom (di-fit hanya pada data latih).

Sitasi: Rahman, M. H. *Diabetes Dataset*. Kaggle, 2024. https://www.kaggle.com/datasets/hasibur013/diabetes-dataset — asal data: Smith, J.W. et al. (1988), *"Using the ADAP learning algorithm to forecast the onset of diabetes mellitus."*

## Struktur Project

```
diabetes_risk_app.ipynb       versi Jupyter Notebook (mandiri: training, evaluasi, prediksi)
diabetes_dataset.csv          data mentah
model.joblib                  model terlatih (hasil training)
metrics.json                  metrik evaluasi (dipakai notebook, app, dan laporan)
src/diabetes_risk_app/
  train.py                    pipeline training
  app.py                      aplikasi Streamlit
```

## Cara Menjalankan

Dependensi dikelola dengan `uv`.

### Versi Jupyter Notebook (utama)

Buka `diabetes_risk_app.ipynb` di Jupyter Lab/Notebook atau VS Code dengan kernel Python dari environment project. Jika Jupyter belum terpasang:

```bash
uv run --with jupyter jupyter lab diabetes_risk_app.ipynb
```

Jalankan cell dari atas ke bawah dari root project. Notebook mencakup seluruh alur: memuat dan membersihkan data, membandingkan dua model dengan CV 5-fold, evaluasi test set, feature importance, menyimpan `model.joblib` + `metrics.json`, dan prediksi pasien baru (ubah nilai dictionary `pasien` lalu jalankan ulang cell prediksi).

### Versi Streamlit (opsional)

```bash
# 1. Training model (menghasilkan model.joblib + metrics.json)
uv run python -m diabetes_risk_app.train

# 2. Jalankan aplikasi
uv run streamlit run src/diabetes_risk_app/app.py
```

Notebook dan aplikasi membaca `model.joblib` dan `metrics.json` dari root project, jadi tidak perlu retrain setiap kali dijalankan.

## Pipeline Training

- Split train/test 80/20 secara stratified (`random_state=42`), 614 data latih dan 154 data uji.
- Imputasi median + scaling (untuk Logistic Regression) dibungkus dalam `Pipeline` agar tidak bocor ke data uji.
- Membandingkan dua model dengan cross-validation 5-fold: **Logistic Regression** dan **Random Forest**.
- Model dengan skor CV terbaik disimpan, lalu dievaluasi pada test set.
- Semua hasil ditulis ke `metrics.json` agar angka di aplikasi dan laporan selalu sama.

## Hasil Model

Model terpilih: **Logistic Regression** (akurasi CV 5-fold 78.82% ± 1.91%; Random Forest 77.20% ± 2.85%).

| Metrik (test set) | Nilai |
|---|---|
| Akurasi | 70.78% |
| Precision | 60.00% |
| Recall | 50.00% |
| ROC AUC | 81.30% |

Confusion matrix (aktual × prediksi): `[[82, 18], [27, 27]]` — 27 dari 54 pasien diabetes berhasil terdeteksi.

Faktor paling berpengaruh: Glukosa (42.7%), BMI (24.9%), jumlah kehamilan (13.6%), dan riwayat diabetes keluarga (8.4%).

> Catatan: dataset tidak seimbang, sehingga precision dan recall dilaporkan bersama akurasi. Angka di atas diambil dari `metrics.json`; jalankan ulang training untuk memperbaruinya.

## Batasan

Aplikasi ini adalah alat bantu edukasi berbasis estimasi statistik, bukan alat diagnosis medis.
