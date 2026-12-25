import json
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Load ONLY the committed seed data. No random generation here.
df = pd.read_csv("data/sales.csv", parse_dates=["date"])
df = df.sort_values(["branch", "drug", "date"])

# 2. Lag features per branch + drug
g = df.groupby(["branch", "drug"])["units_sold"]
df["lag_7"] = g.shift(7)
df["lag_14"] = g.shift(14)
df["rolling_7"] = g.transform(lambda x: x.shift(1).rolling(7).mean())
df["rolling_28"] = g.transform(lambda x: x.shift(1).rolling(28).mean())
df = df.dropna().reset_index(drop=True)

# 3. Time split: train Jan-Sep, test Oct-Dec. Never random split.
train = df[df["date"] < "2025-10-01"]
test = df[df["date"] >= "2025-10-01"]
print("Train:", train.shape, "Test:", test.shape)

features = ["branch", "drug", "category", "unit_price", "promo",
            "is_weekend", "month", "lead_time_days",
            "lag_7", "lag_14", "rolling_7", "rolling_28"]
X_train, y_train = train[features], train["units_sold"]
X_test, y_test = test[features], test["units_sold"]

# 4. Baseline: predict rolling_7 average
baseline_pred = test["rolling_7"]
baseline_mae = mean_absolute_error(y_test, baseline_pred)

# 5. Model
preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), ["branch", "drug", "category"])
], remainder="passthrough")

model = Pipeline([
    ("prep", preprocess),
    ("reg", RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=5, random_state=42, n_jobs=-1))
])

model.fit(X_train, y_train)
pred = np.maximum(model.predict(X_test), 0)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
improvement = (baseline_mae - mae) / baseline_mae * 100

print(f"Baseline MAE: {baseline_mae:.2f}")
print(f"Model MAE:    {mae:.2f}")
print(f"Model RMSE:   {rmse:.2f}")
print(f"Improvement:  {improvement:.1f}%")

# 6. Save model + metrics
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

metrics = {
    "train_rows": int(len(train)),
    "test_rows": int(len(test)),
    "baseline_mae": round(float(baseline_mae), 2),
    "model_mae": round(float(mae), 2),
    "model_rmse": round(float(rmse), 2),
    "improvement_pct": round(float(improvement), 1),
    "data_source": "data/sales.csv (synthetic seed data, 36500 rows, seed=42)",
    "split": "Train 2025-01-01 to 2025-09-30, Test 2025-10-01 to 2025-12-31"
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

print(metrics)