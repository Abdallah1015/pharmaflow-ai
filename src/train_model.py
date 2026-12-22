import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import joblib, os

df = pd.read_csv("data/synthetic/pharmacy_sales.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values(['drug', 'date'])

for lag in [1, 7]:
    df[f'lag_{lag}'] = df.groupby('drug')['qty_sold'].shift(lag)

df['rolling_7'] = df.groupby('drug')['qty_sold'].transform(lambda x: x.rolling(7).mean())
df['day_of_week'] = df['date'].dt.dayofweek
df['month'] = df['date'].dt.month
df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
df['is_rainy'] = df['month'].isin([6,7,8,9]).astype(int)

df = pd.get_dummies(df, columns=['drug'], drop_first=False)
df = df.dropna()

features = [c for c in df.columns if c not in ['date', 'qty_sold', 'revenue']]
X = df[features]
y = df['qty_sold']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

model = HistGradientBoostingRegressor(random_state=42)
model.fit(X_train, y_train)
pred = model.predict(X_test)
print(f"MAE: {mean_absolute_error(y_test, pred):.2f} units")
print(f"Features used: {features}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/forecast_model.pkl")
joblib.dump(features, "models/features.pkl")
print("Model saved!")