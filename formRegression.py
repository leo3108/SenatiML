import streamlit as st
from joblib import load
import pandas as pd

# Cargar los modelos
modelos = {
    "Logistic Regression": load("Logistic Regression.joblib"),
    "Decision Tree Classifier": load("Decision Tree Classifier.joblib"),
    "SVC": load("SVC.joblib"),
}

st.title("Prediccion de transtorno de sueño")

# Formulario
nombre_u = st.text_input("Nombre", "", key="nombre")
genero = st.selectbox("Genero", ["Masculino", "Femenino"], key="genero")
edad = st.number_input("Edad", min_value=1, max_value=110, value=18, key="edad")

ocupacion = st.selectbox(
    "Ocupacion",
    [
        "Ingeniero de software",
        "Doctor",
        "Asesor de ventas",
        "Maestro",
        "Enfermera",
        "Ingeniero(a)",
        "Contador(a)",
        "Cientifico",
        "Abogado",
        "Vendedora",
        "Gerente",
    ],
    key="ocupacion",
)

dur_suenio = st.number_input(
    "Duracion del sueño (0 - 10 Hrs)", min_value=0.0, max_value=10.0, value=8.0, key="dur_suenio"
)
cal_suenio = st.number_input(
    "Calidad del sueño (0 - 10)", min_value=0, max_value=10, value=5, key="cal_suenio"
)

actividad = st.number_input(
    "Tiempo de actividad fisica diaria (0 - 90 min)", min_value=0, max_value=90, value=30, key="actividad"
)
estres = st.number_input(
    "Nivel de estres (0 - 8)", min_value=0, max_value=8, value=3, key="estres"
)
imc = st.selectbox(
    "categoría de IMC", ["Normal", "Sobrepeso", "Obesidad", "Peso Normal"], key="imc"
)
presion = st.text_input("Presion arterial (100-160 / 60-100)", "140/90", key="presion")
fc = st.number_input(
    "Frecuencia cardiaca (60-100)", min_value=60, max_value=100, value=75, key="fc"
)
pasos = st.number_input(
    "Pasos diarios (3K - 10K)", min_value=3000, max_value=10000, value=3000, key="pasos"
)

if st.button("Predecir con los modelos"):
    input_data = pd.DataFrame({
        "ID Persona": [0],
        "Género": [genero],
        "Edad": [edad],
        "Ocupación": [ocupacion],
        "Duración del sueño": [dur_suenio],
        "Calidad del sueño": [cal_suenio],
        "Nivel de actividad física": [actividad],
        "Nivel de estrés": [estres],
        "Categoría de IMC": [imc],
        "Presión arterial": [presion],
        "Frecuencia cardíaca": [fc],
        "Pasos diarios": [pasos],
    })

    resultados = []
    for nombreModelo, modelo in modelos.items():
        pred = modelo.predict(input_data)
        resultados.append({
            "Modelo": nombreModelo,
            "Transtorno del sueño": f"{pred[0]}",
        })

    df_resultados = pd.DataFrame(resultados)
    tabla_html = df_resultados.to_html(index=False, classes="styled_table")

    css = """
<style>
.styled_table {
    border-collapse: collapse;
    font-family: sans-serif;
    font-size: 16px;
    width: 100%;
}
.styled_table th, .styled_table td {
    border: 1px solid #555;
    padding: 8px 12px;
    text-align: left;
}
</style>
"""

    st.subheader("Resultados de la predicción:")
    st.write(f"Estimado, {nombre_u}, estos son tus resultados para cada modelo de ML:")
    st.markdown(css, unsafe_allow_html=True)
    st.markdown(tabla_html, unsafe_allow_html=True)