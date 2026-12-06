import streamlit as st

pg = st.navigation([
    st.Page("formClassifier.py", title="Modelo Clasificacion", 
    icon="🌙"),
    st.Page("formRegression.py", title="Modelo Regresion", 
    icon="🌙"),
])

st.set_page_config(page_title="ML", layout="wide")
# st.title("Mi App Machine Learning")

pg.run()