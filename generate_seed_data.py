import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # fixed seed = reproducible

branches = ["Abuja Central", "Wuse", "Garki", "Lugbe", "Kubwa"]
branch_factor = {"Abuja Central": 1.3, "Wuse": 1.15, "Garki": 1.0, "Lugbe": 0.8, "Kubwa": 0.9}

# drug, category, base_daily_demand, unit_price_ngn, rainy_season_boost
drugs = [
    ("Paracetamol 500mg", "Painkiller", 45, 500, 1.0),
    ("Ibuprofen 400mg", "Painkiller", 22, 800, 1.0),
    ("Diclofenac 50mg", "Painkiller", 15, 900, 1.0),
    ("Amoxicillin 500mg", "Antibiotic", 28, 2500, 1.1),
    ("Ciprofloxacin 500mg", "Antibiotic", 14, 3000, 1.0),
    ("Azithromycin 500mg", "Antibiotic", 11, 4500, 1.1),
    ("Artemether-Lumefantrine", "Antimalarial", 20, 3500, 1.8),
    ("Artesunate", "Antimalarial", 8, 5000, 1.7),
    ("Metformin 500mg", "Diabetes", 18, 1500, 1.0),
    ("Glimepiride 2mg", "Diabetes", 10, 2000, 1.0),
    ("Amlodipine 5mg", "Hypertension", 16, 1200, 1.0),
    ("Lisinopril 10mg", "Hypertension", 12, 1800, 1.0),
    ("Omeprazole 20mg", "GIT", 19, 1600, 1.0),
    ("ORS Sachet", "GIT", 25, 300, 1.4),
    ("Cetirizine 10mg", "Allergy", 13, 700, 1.3),
    ("Vitamin C 1000mg", "Supplement", 21, 2000, 1.2),
    ("Folic Acid 5mg", "Supplement", 9, 600, 1.0),
    ("Cough Syrup 100ml", "Cold", 17, 2200, 0.7),
    ("Eye Drops", "Eye", 7, 1500, 1.2),
    ("Antiseptic 250ml", "First Aid", 10, 1800, 1.0),
]

dates = pd.date_range("2025-01-01", periods=365, freq="D")
rows = []

for date in dates:
    is_weekend = int(date.dayofweek >= 5)
    month = date.month
    rainy = month in [6, 7, 8, 9]
    harmattan = month in [12, 1, 2]

    for branch in branches:
        for drug, category, base, price, rainy_boost in drugs:
            promo = int(rng.random() < 0.08)  # 8% of days on promo
            price_today = int(price * (0.85 if promo else rng.uniform(0.97, 1.03)))

            demand = base * branch_factor[branch]
            if rainy:
                demand *= rainy_boost
            if harmattan and category == "Cold":
                demand *= 1.6
            if is_weekend and category == "Painkiller":
                demand *= 1.25
            if promo:
                demand *= rng.uniform(1.3, 1.6)

            # price effect: cheaper than base price sells a bit more
            demand *= (price / price_today) ** 0.5

            units_sold = int(rng.poisson(max(demand, 0.1)))
            lead_time = int(rng.integers(2, 8))  # 2 to 7 days
            stock_on_hand = int(max(0, rng.normal(units_sold * rng.uniform(3, 10), 10)))

            rows.append({
                "date": date.date(),
                "branch": branch,
                "drug": drug,
                "category": category,
                "unit_price": price_today,
                "promo": promo,
                "is_weekend": is_weekend,
                "month": month,
                "stock_on_hand": stock_on_hand,
                "lead_time_days": lead_time,
                "units_sold": units_sold,
            })

df = pd.DataFrame(rows)
df.to_csv("data/sales.csv", index=False)
print(df.shape)
print(df.head())
print(df.groupby("drug")["units_sold"].mean().sort_values(ascending=False))