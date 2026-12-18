"""Contoh memakai model tersimpan pada data baru (tanpa preprocessing manual)."""
import joblib
import pandas as pd

model = joblib.load("models/stroke_dt_pipeline.joblib")

pasien_baru = pd.DataFrame([
    {"gender": "Male", "age": 67, "hypertension": 1, "heart_disease": 1, "ever_married": "Yes",
     "work_type": "Private", "Residence_type": "Urban", "avg_glucose_level": 228.7,
     "bmi": None, "smoking_status": "formerly smoked"},
    {"gender": "Female", "age": 24, "hypertension": 0, "heart_disease": 0, "ever_married": "No",
     "work_type": "Private", "Residence_type": "Rural", "avg_glucose_level": 85.0,
     "bmi": 22.5, "smoking_status": "never smoked"},
])

hasil = pasien_baru.copy()
hasil["P(stroke)"] = model.predict_proba(pasien_baru)[:, 1].round(3)
hasil["Prediksi"] = model.predict(pasien_baru)
print(hasil[["age", "hypertension", "heart_disease", "avg_glucose_level", "P(stroke)", "Prediksi"]])
print("\nCatatan: ini alat belajar, bukan alat diagnosis medis.")
