# PRD — Aplikasi Prediksi Risiko Diabetes

Projek akhir mata kuliah Sistem Cerdas. Metode: **learning** (supervised learning — klasifikasi biner), dibangun dengan scikit-learn dan Streamlit.

## 1. Ringkasan

Aplikasi web sederhana: pengguna memasukkan 8 parameter medis seorang pasien, aplikasi memprediksi apakah pasien berisiko diabetes beserta probabilitasnya, lalu menampilkan bukti kualitas model (metrik evaluasi) sebagai penanda bahwa ini sistem yang "belajar" dari data, bukan sekadar form statis.

Deliverable: aplikasi yang bisa didemokan + data evaluasi (`metrics.json`) yang siap dipakai menulis laporan (laporan itu sendiri di luar scope PRD ini).

## 2. Dataset

File sudah tersedia: `diabetes_dataset.csv` di root project (768 baris, 9 kolom).

- Fitur: `Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age`
- Target: `Outcome` (1 = diabetes, 0 = tidak)

**Peringatan penting:** nilai `0` pada kolom `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` adalah **data hilang**, bukan nol sungguhan. Wajib diperlakukan sebagai missing value (mis. ganti dengan median kolom) sebelum melatih model. Kalau dilewatkan, hasil evaluasi jadi tidak valid.

Sitasi untuk laporan: Rahman, M. H. *Diabetes Dataset*. Kaggle, 2024. https://www.kaggle.com/datasets/hasibur013/diabetes-dataset — asal data: Smith, J.W. et al. (1988), *"Using the ADAP learning algorithm to forecast the onset of diabetes mellitus."*

## 3. Fitur yang dibangun

1. **Pipeline training** (script terpisah dari app):
   - Preprocessing sesuai peringatan di atas.
   - Latih minimal dua model klasik scikit-learn (sarankan Logistic Regression dan Random Forest), bandingkan dengan cross-validation, simpan yang terbaik.
   - Split train/test 80/20 + cross-validation 5-fold, `random_state` tetap agar hasil reproducible.
   - Simpan model hasil latih (`model.joblib`) dan metrik evaluasi — akurasi, precision, recall, confusion matrix — ke file (`metrics.json`) di root project untuk dipakai app dan laporan.
2. **Aplikasi Streamlit**:
   - Form input 8 parameter pasien dengan label Indonesia yang jelas (satuan disertakan, mis. mg/dL).
   - Hasil prediksi: positif/negatif + probabilitas.
   - Faktor risiko terbesar (feature importance) agar prediksi bisa dijelaskan saat presentasi.
   - Bagian "kualitas model": tampilkan metrik dan confusion matrix dari `metrics.json`.
3. Bahasa antarmuka: Indonesia.

## 4. Di luar scope — jangan dibuat

- Deep learning / neural network (dataset kecil, ML klasik cukup dan lebih mudah dipertahankan)
- Deployment cloud, Docker, CI/CD
- Database, login, multi-user, API/backend terpisah
- Hyperparameter tuning ekstensif (default scikit-learn sudah memadai)
- Dashboard EDA interaktif

## 5. Struktur & yang sudah ada

Project sudah ter-setup dengan `uv`; dependensi (pandas, scikit-learn, streamlit, joblib) sudah terpasang di `uv.lock` — jangan menambah dependensi baru. File yang diharapkan:

- `src/diabetes_risk_app/train.py` — pipeline training
- `src/diabetes_risk_app/app.py` — aplikasi Streamlit
- `model.joblib`, `metrics.json` — hasil training, di root project

Jangan mengubah: `pyproject.toml`, `uv.lock`, `diabetes_dataset.csv`, `src/diabetes_risk_app/__init__.py`.

## 6. Cara menjalankan

```bash
uv run python -m diabetes_risk_app.train          # training, menghasilkan model.joblib + metrics.json
uv run streamlit run src/diabetes_risk_app/app.py  # aplikasi
```

## 7. Acceptance criteria

- `train.py` selesai tanpa error, mencetak perbandingan skor kedua model, dan menghasilkan `model.joblib` + `metrics.json`.
- Akurasi model terbaik pada test set berada di rentang wajar **0.70–0.82**. Di luar rentang itu = hampir pasti ada bug preprocessing (cek peringatan dataset).
- Aplikasi jalan: form terisi, prediksi mengembalikan hasil + probabilitas.
- Sanity check manual: prediksikan 3–5 baris dari dataset itu sendiri; hasil harus konsisten dengan `Outcome` aslinya pada mayoritas baris.
- Metrik evaluasi tampil di aplikasi dan angkanya sama dengan `metrics.json`.

## 8. Catatan untuk laporan (penting)

Dataset ini **imbalanced** (500 negatif vs 268 positif) — akurasi saja menyesatkan. Pastikan precision dan recall ikut dievaluasi dan dilaporkan; ini poin nilai dari dosen. Semua angka laporan diambil dari `metrics.json` supaya konsisten dengan app yang didemokan.

## 9. Urutan pengerjaan yang disarankan

1. Tulis & jalankan `train.py`, verifikasi metrik masuk acceptance criteria.
2. Tulis `app.py`, uji manual dengan baris dataset.
3. Commit semua ke git (termasuk `model.joblib` dan `metrics.json` agar app jalan tanpa retrain).
