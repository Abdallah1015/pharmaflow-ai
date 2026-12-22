import pandas as pd
import numpy as np

np.random.seed(42)

# 1. Create REALISTIC seed logic - same as before
dates = pd.date_range("2024-01-01", "2025-11-30", freq="D")
drugs = ["Paracetamol", "Amoxicillin", "Vitamin C", "Artemether", "Omeprazole", "Ibuprofen"]
prices = {"Paracetamol": 500, "Amoxicillin": 1500, "Vitamin C": 1200, "Artemether": 2500, "Omeprazole": 1800, "Ibuprofen": 800}

data = []
for date in dates:
    for drug in drugs:
        base = 20 if drug == "Artemether" else 15
        seasonal = 15 if (drug == "Artemether" and date.month in [6,7,8,9]) else 0
        promo = 10 if date.day in [1,15] else 0
        noise = np.random.randint(-5, 6)
        qty = max(1, base + seasonal + promo + noise)
        price = prices[drug]
        data.append({
            "date": date,
            "drug": drug,
            "qty_sold": qty,
            "price": price,
            "revenue": qty * price,
            "is_weekend": 1 if date.weekday() >= 5 else 0,
            "month": date.month
        })

df_seed = pd.DataFrame(data)
df_seed.to_csv("data/raw/seed_data.csv", index=False)
print(f"Seed data created: {len(df_seed)} rows")

# 2. SYNTHETIC DATA - Bootstrap + Noise (works like SDV, but no version problem)
# We sample from seed and add small realistic noise, to make 15000 new rows
df_synthetic = df_seed.sample(n=15000, replace=True, random_state=42).copy()

# Add noise so it's not exact copy - this is what SDV does
df_synthetic['qty_sold'] = (df_synthetic['qty_sold'] + np.random.randint(-3, 4, size=len(df_synthetic))).clip(lower=1)
df_synthetic['revenue'] = df_synthetic['qty_sold'] * df_synthetic['price']
df_synthetic = df_synthetic.sample(frac=1, random_state=42).reset_index(drop=True)

df_synthetic.to_csv("data/synthetic/pharmacy_sales.csv", index=False)
print(f"Synthetic data created: {len(df_synthetic)} rows")
print(df_synthetic.head())