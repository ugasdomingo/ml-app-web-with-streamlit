import streamlit as st
import pickle
import numpy as np
import os

# Configuración de la página
st.set_page_config(
    page_title='Predictor de Diabetes',
    page_icon='🩺',
    layout='centered'
)

# Cargar modelo
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'modelo_diabetes_st.pkl')

@st.cache_resource
def cargar_modelo():
    with open(MODEL_PATH, 'rb') as f:
        return pickle.load(f)

artefacto = cargar_modelo()
modelo    = artefacto['modelo']
scaler    = artefacto['scaler']
features  = artefacto['features']

# ─── UI ──────────────────────────────────────────────────────────────────────
st.title('🩺 Predictor de Diabetes')
st.markdown('Introduce los datos del paciente y obtén una predicción instantánea.')

st.divider()

col1, col2 = st.columns(2)

with col1:
    pregnancies  = st.number_input('Embarazos (Pregnancies)', 0, 20, 1)
    glucose      = st.number_input('Glucosa (mg/dL)', 50, 250, 120)
    blood_press  = st.number_input('Presión arterial (mm Hg)', 40, 140, 70)
    skin         = st.number_input('Grosor pliegue cutáneo (mm)', 5, 100, 20)

with col2:
    insulin      = st.number_input('Insulina sérica (mu U/ml)', 10, 900, 80)
    bmi          = st.number_input('IMC (BMI)', 10.0, 70.0, 25.0, step=0.1)
    dpf          = st.number_input('Pedigrí de diabetes (DPF)', 0.0, 2.5, 0.5, step=0.001)
    age          = st.number_input('Edad', 18, 100, 30)

st.divider()

if st.button('Predecir', type='primary', use_container_width=True):
    valores = [pregnancies, glucose, blood_press, skin, insulin, bmi, dpf, age]
    X       = np.array([valores])
    X_sc    = scaler.transform(X)

    pred  = modelo.predict(X_sc)[0]
    proba = modelo.predict_proba(X_sc)[0][1]

    st.divider()

    if pred == 1:
        st.error(f'### ⚠️ POSITIVO — El modelo predice diabetes')
        st.metric('Probabilidad de diabetes', f'{proba:.1%}')
        st.info('Esta es una predicción de un modelo estadístico. Consulta a un médico para diagnóstico definitivo.')
    else:
        st.success(f'### ✅ NEGATIVO — El modelo no detecta diabetes')
        st.metric('Probabilidad de diabetes', f'{proba:.1%}')

    # Mostrar los inputs del usuario
    with st.expander('Ver datos introducidos'):
        df_input = dict(zip(features, valores))
        st.json(df_input)

    # Gráfico de probabilidad
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 1.5))
    ax.barh(['No diabetes', 'Diabetes'],
            [1 - proba, proba],
            color=['#27ae60', '#e74c3c'])
    ax.set_xlim(0, 1)
    ax.set_xlabel('Probabilidad')
    ax.set_title('Distribución de probabilidades')
    st.pyplot(fig)

st.divider()
st.caption('Modelo: GradientBoosting | Dataset: Pima Indians Diabetes | 4Geeks Academy')
