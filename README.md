# PharmaFlow AI: Pharmacy Demand Forecast

Live app: https://pharmaflow-ai-lpt2x22bu9xdmlafvf6kxb.streamlit.app/

Forecast daily drug demand per branch and recommend reorder quantities.

## Data
Synthetic seed data, NOT real pharmacy data.
`data/sales.csv`: 36,500 rows, 20 drugs, 5 branches, 365 days in 2025.
Generated once by `generate_seed_data.py` with fixed seed 42, with rainy season, weekend, promo, and price effects built in. Committed to GitHub as source of truth.

## Method
- Features: branch, drug, category, price, promo, weekend, month, lead time, lag 7, lag 14, rolling 7, rolling 28
- Model: Random Forest, 120 trees, max_depth 14
- Split: Train Jan-Sep 2025 (24,500 rows), Test Oct-Dec 2025 (9,200 rows). Time split, no leakage.
- Training loads only `data/sales.csv`. No random generation in training.

## Results
- Baseline (7-day rolling average) MAE: 4.36 units/day
- Model MAE: 3.75 units/day
- Model RMSE: 4.91
- Improvement: 14.0% over baseline on unseen test data

## App
Select branch and drug, set horizon, stock, and lead time.
Outputs forecast/day, horizon demand, days of stock left, safety stock, reorder point, and recommended order.

## Run Locally
pip install -r requirements.txt
python src/train_model.py
streamlit run app.py

## Limitations
Synthetic data, so patterns reflect assumptions in the generator, not a real pharmacy. Next step is retraining on real sales data with the same pipeline.