import json
import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="PharmaFlow AI", layout="wide")
st.title("PharmaFlow AI: Pharmacy Demand Forecast")
st.caption("Synthetic seed data: 36,500 rows, 20 drugs, 5 branches, 2025. Model trained only on data/sales.csv")

@st.cache_data
def load_data():
    df = pd.read_csv("data/sales.csv", parse_dates=["date"])
    return df.sort_values(["branch", "drug", "date"])

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        return pickle.load(f)

df = load_data()
model = load_model()
with open("metrics.json") as f:
    metrics = json.load(f)

# Sidebar
branch = st.sidebar.selectbox("Branch", sorted(df["branch"].unique()))
drug = st.sidebar.selectbox("Drug", sorted(df["drug"].unique()))
horizon = st.sidebar.selectbox("Forecast horizon (days)", [7, 14, 30], index=1)
promo = st.sidebar.checkbox("Promo planned?", value=False)

sub = df[(df["branch"] == branch) & (df["drug"] == drug)].copy()
latest = sub.iloc[-1]

current_stock = st.sidebar.number_input("Current stock (units)", min_value=0, value=int(latest["stock_on_hand"]))
lead_time = st.sidebar.number_input("Lead time (days)", min_value=1, max_value=14, value=int(latest["lead_time_days"]))

# Build features from latest history
sales = sub["units_sold"]
features = pd.DataFrame([{
    "branch": branch,
    "drug": drug,
    "category": latest["category"],
    "unit_price": latest["unit_price"],
    "promo": int(promo),
    "is_weekend": 0,
    "month": int(latest["month"]),
    "lead_time_days": int(lead_time),
    "lag_7": sales.iloc[-7],
    "lag_14": sales.iloc[-14],
    "rolling_7": sales.iloc[-7:].mean(),
    "rolling_28": sales.iloc[-28:].mean(),
}])

daily_forecast = float(max(model.predict(features)[0], 0))
horizon_demand = daily_forecast * horizon
safety_stock = 1.65 * metrics["model_rmse"] * np.sqrt(lead_time)
reorder_point = daily_forecast * lead_time + safety_stock
order_qty = int(max(np.ceil(horizon_demand + safety_stock - current_stock), 0))
days_cover = current_stock / daily_forecast if daily_forecast > 0 else 0

if days_cover <= lead_time:
    status = "🔴 Urgent: order now"
elif days_cover <= horizon:
    status = "🟡 Watch: order soon"
else:
    status = "🟢 OK: stock covers horizon"

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast / day", f"{daily_forecast:.1f} units")
c2.metric(f"Demand next {horizon} days", f"{horizon_demand:.0f} units")
c3.metric("Days of stock left", f"{days_cover:.1f} days")
c4.metric("Recommended order", f"{order_qty} units")

st.subheader(status)
st.write(f"Reorder point: **{reorder_point:.0f} units** | Safety stock: **{safety_stock:.0f} units** | Current stock: **{current_stock} units**")

# Chart
st.subheader(f"Sales history: {drug} at {branch} (last 90 days)")
chart = sub.tail(90).set_index("date")["units_sold"]
st.line_chart(chart)

# Model performance
st.subheader("Model performance (test: Oct-Dec 2025, unseen)")
m1, m2, m3 = st.columns(3)
m1.metric("Baseline MAE", metrics["baseline_mae"])
m2.metric("Model MAE", metrics["model_mae"])
m3.metric("Improvement", f"{metrics['improvement_pct']}%")
st.caption(metrics["data_source"] + " | " + metrics["split"])