import streamlit as st
import pickle
import numpy as np

# ==============================
# 1. Load Model
# ==============================
# Pastikan file 'TEORI DATA MINING.pkcls' ada di folder yang sama dengan file .py ini
with open('TEORI DATA MINING.pkcls', 'rb') as file:
    model = pickle.load(file)

# ==============================
# 2. Judul Aplikasi
# ==============================
st.title("🌸 Iris Flower Classification App")
st.write("Aplikasi ini memprediksi kategori bunga iris berdasarkan 4 fitur utama.")

# ==============================
# 3. Input Fitur dari User
# ==============================
st.header("Masukkan Nilai Fitur")

sepal_length = st.number_input("Sepal Length (cm)", min_value=0.0, step=0.1)
sepal_width = st.number_input("Sepal Width (cm)", min_value=0.0, step=0.1)
petal_length = st.number_input("Petal Length (cm)", min_value=0.0, step=0.1)
petal_width = st.number_input("Petal Width (cm)", min_value=0.0, step=0.1)

# ==============================
# 4. Tombol Prediksi
# ==============================
if st.button("Prediksi Kategori"):
    features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])

    # Jika model Orange tidak memiliki .predict, gunakan callable langsung
    try:
        prediction = model.predict(features)
    except AttributeError:
        prediction = model(features)

    label_map = {
        0: "Iris Setosa",
        1: "Iris Versicolor",
        2: "Iris Virginica"
    }

    pred_label = label_map.get(prediction[0], str(prediction[0]))

    # ==============================
    # 5. Hasil Prediksi
    # ==============================
    st.subheader("Hasil Prediksi:")
    st.success(f"🌼 Kategori Bunga: *{pred_label}*")

    st.write("Fitur yang dimasukkan:")
    st.json({
        "Sepal Length": sepal_length,
        "Sepal Width": sepal_width,
        "Petal Length": petal_length,
        "Petal Width": petal_width
    })
