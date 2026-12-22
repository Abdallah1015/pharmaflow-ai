# PharmaFlow AI - Demand Forecasting + Inventory Optimizer

A pharmacy in Kaduna loses money 2 ways: drugs expire from overstock, and customers leave from understock. This project solves both.

## What it does
- Forecasts demand for 30 days using ML (HistGradientBoosting)
- Uses Linear Programming (PuLP) to recommend optimal order quantity
- Minimizes: Holding Cost + Stockout Cost + Ordering Cost

## Results
- MAE: 2.59 units
- Synthetic Data: 15,000 rows
- Example: For forecast 400, stock 100 -> Order 300 units

## Tech Stack
Python, Pandas, Scikit-learn, PuLP, Streamlit

## How to run
pip install -r requirements.txt
python src/generate_data.py
python src/train_model.py
python src/optimize.py
streamlit run app.py