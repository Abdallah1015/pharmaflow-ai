import streamlit as st
from src.optimize import optimize_order

st.title("PharmaFlow AI - Pharmacy Inventory Optimizer")
st.write("Forecast demand + Optimize order quantity to minimize cost")

drug = st.selectbox("Select Drug", ["Paracetamol", "Amoxicillin", "Vitamin C", "Artemether", "Omeprazole", "Ibuprofen"])
forecast = st.number_input("Forecasted demand for next 30 days", value=400)
stock = st.number_input("Current stock", value=100)

if st.button("Calculate Optimal Order"):
    order = optimize_order(forecast, stock)
    st.success(f"Order {order} units of {drug}")
    st.write(f"Money saved by not overstocking: Approx ₦{max(0, (forecast - order))*500:,}")