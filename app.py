import streamlit as st
import pandas as pd
import numpy as np
import pickle as pl
import os


st.set_page_config(page_title="Kidney Disease Prediction", layout='centered')
st.title("🩺 Kidney Disease Prediction App")
st.write("Enter patient medical details to predict Chronic Kidney Disease (CKD).")
Model_path = 'model.pkl'
if not os.path.exists(Model_path):
    st.error("❌ model.pkl not found. Please place it in the same folder as app.py")
    st.stop()
with open(Model_path, 'rb') as files:
    model=pl.load(files)
st.subheader("🧪 Patient Details")
rc = st.number_input('Red Blood Cell Count', min_value=2.0, max_value=8.0, step=1.0)
pcv = st.number_input('Packed Cell Volume', min_value=20.0, max_value=55.0, step=1.0)
hemo = st.number_input('Hemoglobin', min_value=5.0, max_value=18.0, step=1.0)
sod = st.number_input('Sodium', min_value=120.0, max_value=160.0, step=1.0)
pc = st.selectbox('Pus Cell (pc)', options=[0,1], format_func=lambda x: 'Normal' if x==0 else 'Abnormal', key='pc_select')
rbc = st.selectbox('Red Blood Cells (rbc)', options=[0,1], format_func=lambda x: 'Normal' if x==0 else 'Abnormal', key='rbc_select')
sg = st.number_input('Specific Gravity', min_value=1.005, max_value=1.030, step=0.005)
if st.button('🔍Predict'):

    input_data = np.array([[rc, pcv, hemo, sod, pc, rbc, sg]])

    prediction = model.predict(input_data)[0]
    prob = model.predict_proba(input_data)[0]

    st.subheader('📊 Prediction result')

    st.write("CKD probability:", round(prob[0]*100, 2), "%")
    st.write("Healthy probability:", round(prob[1]*100, 2), "%")

    if prediction == 0:   # 0 = CKD (from your training)
        st.error("⚠️ High Risk of Chronic Kidney Disease (CKD)")
    else:
        st.success("✅ Low Risk — No Chronic Kidney Disease detected")

