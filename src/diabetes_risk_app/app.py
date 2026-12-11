"""Aplikasi Streamlit prediksi risiko diabetes."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "model.joblib"
METRICS_PATH = ROOT / "metrics.json"

FEATURES = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
]
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
LABELS = {
    "Pregnancies": "Jumlah kehamilan",
    "Glucose": "Glukosa plasma (mg/dL)",
    "BloodPressure": "Tekanan darah diastolik (mmHg)",
    "SkinThickness": "Ketebalan lipatan kulit (mm)",
    "Insulin": "Insulin serum (µU/mL)",
    "BMI": "Indeks massa tubuh / BMI (kg/m²)",
    "DiabetesPedigreeFunction": "Riwayat diabetes keluarga (skor)",
    "Age": "Usia (tahun)",
}

st.set_page_config(page_title="Prediksi Risiko Diabetes", page_icon="🩺", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


if not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.error(
        "Model belum tersedia. Jalankan `uv run python -m diabetes_risk_app.train` "
        "terlebih dahulu."
    )
    st.stop()

model = load_model()
metrics = load_metrics()

st.title("🩺 Prediksi Risiko Diabetes")
st.caption(
    "Masukkan 8 parameter medis pasien. Model machine learning akan memperkirakan "
    "risiko diabetes beserta probabilitasnya."
)

tab_prediksi, tab_kualitas = st.tabs(["Prediksi", "Kualitas Model"])

with tab_prediksi:
    with st.form("form_prediksi"):
        st.subheader("Data Pasien")
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.number_input(
                LABELS["Pregnancies"], min_value=0, max_value=20, value=3, step=1
            )
            glucose = st.number_input(
                LABELS["Glucose"],
                min_value=0,
                max_value=300,
                value=117,
                step=1,
                help="Isi 0 jika tidak diukur; model akan memakai nilai median.",
            )
            blood_pressure = st.number_input(
                LABELS["BloodPressure"],
                min_value=0,
                max_value=200,
                value=72,
                step=1,
                help="Isi 0 jika tidak diukur; model akan memakai nilai median.",
            )
            skin_thickness = st.number_input(
                LABELS["SkinThickness"],
                min_value=0,
                max_value=100,
                value=29,
                step=1,
                help="Isi 0 jika tidak diukur; model akan memakai nilai median.",
            )
        with col2:
            insulin = st.number_input(
                LABELS["Insulin"],
                min_value=0,
                max_value=900,
                value=125,
                step=1,
                help="Isi 0 jika tidak diukur; model akan memakai nilai median.",
            )
            bmi = st.number_input(
                LABELS["BMI"],
                min_value=0.0,
                max_value=70.0,
                value=32.3,
                step=0.1,
                format="%.1f",
                help="Isi 0 jika tidak diukur; model akan memakai nilai median.",
            )
            pedigree = st.number_input(
                LABELS["DiabetesPedigreeFunction"],
                min_value=0.0,
                max_value=3.0,
                value=0.37,
                step=0.01,
                format="%.2f",
            )
            age = st.number_input(
                LABELS["Age"], min_value=1, max_value=120, value=29, step=1
            )

        submitted = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if submitted:
        row = pd.DataFrame(
            [
                {
                    "Pregnancies": pregnancies,
                    "Glucose": glucose,
                    "BloodPressure": blood_pressure,
                    "SkinThickness": skin_thickness,
                    "Insulin": insulin,
                    "BMI": bmi,
                    "DiabetesPedigreeFunction": pedigree,
                    "Age": age,
                }
            ]
        )
        row[ZERO_AS_MISSING] = row[ZERO_AS_MISSING].replace(0, float("nan"))

        prediction = int(model.predict(row)[0])
        probability = float(model.predict_proba(row)[0, 1])

        st.divider()
        if prediction == 1:
            st.error("### Hasil: Berisiko diabetes")
        else:
            st.success("### Hasil: Tidak berisiko diabetes")
        st.metric("Probabilitas diabetes", f"{probability:.1%}")
        st.progress(probability)
        st.caption(
            "Ambang keputusan 50%. Angka ini adalah estimasi statistik dari data, "
            "bukan diagnosis medis."
        )

    st.divider()
    st.subheader("Faktor yang Paling Memengaruhi Prediksi")
    importance = pd.DataFrame(
        {
            "Fitur": [LABELS[name] for name in metrics["feature_importance"]],
            "Pengaruh": list(metrics["feature_importance"].values()),
        }
    ).sort_values("Pengaruh", ascending=True)
    st.bar_chart(importance, x="Pengaruh", y="Fitur", horizontal=True, height=320)
    st.caption(
        "Feature importance global dari model terpilih. Glukosa, BMI, dan riwayat "
        "keluarga umumnya menjadi faktor risiko terbesar."
    )

with tab_kualitas:
    st.subheader("Evaluasi pada Test Set")
    st.caption(
        f"Model terpilih: **{metrics['model']}** · "
        f"{metrics['n_train']} data latih · {metrics['n_test']} data uji"
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Akurasi", f"{metrics['accuracy']:.2%}")
    c2.metric("Precision", f"{metrics['precision']:.2%}")
    c3.metric("Recall", f"{metrics['recall']:.2%}")
    c4.metric("ROC AUC", f"{metrics['roc_auc']:.2%}")

    st.info(
        "Dataset tidak seimbang (500 negatif, 268 positif), sehingga akurasi saja "
        "tidak cukup. Precision dan recall menunjukkan seberapa andal model "
        "mendeteksi pasien berisiko."
    )

    col_cm, col_cv = st.columns(2)
    with col_cm:
        st.markdown("**Confusion Matrix**")
        cm = metrics["confusion_matrix"]
        cm_df = pd.DataFrame(
            cm,
            index=["Aktual: tidak diabetes", "Aktual: diabetes"],
            columns=["Prediksi: tidak diabetes", "Prediksi: diabetes"],
        )
        st.dataframe(cm_df, width="stretch")

    with col_cv:
        st.markdown("**Perbandingan Model (CV 5-fold)**")
        cv_df = pd.DataFrame(
            {
                "Model": list(metrics["cv_scores"]),
                "Akurasi CV": [
                    f"{score['mean']:.2%} ± {score['std']:.2%}"
                    for score in metrics["cv_scores"].values()
                ],
            }
        )
        st.dataframe(cv_df, width="stretch", hide_index=True)

    st.caption(
        "Semua angka di halaman ini dibaca langsung dari `metrics.json`, file yang "
        "sama dengan bahan laporan."
    )
