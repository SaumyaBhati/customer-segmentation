import streamlit as st
import numpy as np
import pickle

model = pickle.load(open("kmeans_model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("Customer Segmentation")

income = st.number_input("Income", min_value=0.0)
spending = st.number_input("Spending Score", min_value=0.0)

if st.button("Predict"):
    data = np.array([[income, spending]])
    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)

    st.write("Cluster:", int(prediction[0]))