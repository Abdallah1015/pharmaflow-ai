import pandas as pd
import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

print("Training PharmaFlow V2 - Time-Based Split, No Leakage...")

# Time-ordered seed data - sorted by date, past only
np.random.seed(42)
dates = pd.date_range("2024-01-01", periods=24, freq="ME")
data = []
for i, d in enumerate(dates):
    for drug in ["Paracetamol", "Amoxicillin"]:
        prev = 100 + i*2 + np.random.randint(-10, 10)
        prev2 = 90 + i*2 + np.random.randint(-10, 10)
        promo = 1 if i % 4 == 0 else 0
        sales = 100 + i*2 + (15 if promo==1 else 0) + np.random.randint(-5, 15)
        data.append([d, d.month, 500, promo, prev, prev2, sales])

df = pd.DataFrame(data, columns=["date","month","price","promo","prev_month_sales","sales_2_months_ago","sales"])
df = df.sort_values("date")  # TIME ORDER - CRITICAL

# TIME-BASED SPLIT - NOT RANDOM
split_date = df["date"].quantile(0.8)
train = df[df["date"] <= split_date]
test = df[df["date"] > split_date]

features = ["month","price","promo","prev_month_sales","sales_2_months_ago"]
X_train = train[features]
y_train = train["sales"]
X_test = test[features]
y_test = test["sales"]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

mae = mean_absolute_error(y_test, model.predict(X_test))
print(f"Train: {len(train)} rows up to {split_date.date()}")
print(f"Test: {len(test)} rows after {split_date.date()}")
print(f"MAE (Time Split): {mae:.2f}")

# Save to BOTH places so app.py can find it
with open("model.pkl","wb") as f:
    pickle.dump(model, f)
os.makedirs("models", exist_ok=True)
with open("models/model.pkl","wb") as f:
    pickle.dump(model, f)

print("Saved model.pkl + models/model.pkl ✅")