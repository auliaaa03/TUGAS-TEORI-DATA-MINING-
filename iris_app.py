import streamlit as st
import pickle
import numpy as np

# ==============================
# 1. Load Model
# ==============================
with open('TEORI DATA MINING.pkcls', 'rb') as file:
    model = pickle.load(file)

# ==============================
# 2. Judul Aplikasi
# ==============================
st.title("🌸 Iris Flower Classification App (Orange Compatible)")
st.write("Aplikasi ini memprediksi kategori bunga iris berdasarkan 4 fitur utama.")

# ==============================
# 3. Input Fitur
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
    try:
        import Orange
        # Buat instance data table Orange dari input user
        from Orange.data import Table, Domain, ContinuousVariable
        domain = Domain([
            ContinuousVariable("sepal length"),
            ContinuousVariable("sepal width"),
            ContinuousVariable("petal length"),
            ContinuousVariable("petal width")
        ])
        test_data = Table(domain, [[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model(test_data)  # Panggil model Orange
        pred_label = str(prediction[0])  # Ambil hasil prediksi pertama

    except ImportError:
        # Jika Orange tidak ada, fallback ke scikit-learn style
        features = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        prediction = model.predict(features)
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

