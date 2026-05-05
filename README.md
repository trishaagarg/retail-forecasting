# Retail Revenue Forecasting & Customer Intelligence

A decision-support prototype built on 1M+ transactions from a UK online retailer, framed as: *"What would a category manager need to make better inventory and marketing decisions?"*

## What it does

**Tab 1 — Revenue Forecast:** Compares a 4-week moving average baseline against Facebook Prophet on weekly aggregated revenue. Evaluated on MAPE against a held-out test window.

**Tab 2 — Customer Segments:** RFM segmentation (Recency, Frequency, Monetary) across 5,878 customers, scored 1–5 and mapped to actionable segments.

**Tab 3 — Business Insights:** Segment-level recommended actions with estimated revenue impact.

## Key findings

- Baseline (4-week MA) achieved **14.3% MAPE** on the holdout set
- Prophet achieved **17.1% MAPE** — did not outperform the baseline
- Conclusion: weekly seasonality is strong enough that a simple lag model works well. For a client without ML infrastructure, the simpler model is the right call.
- **824 At Risk customers** averaging £1,983 spend — a 20% reactivation rate represents ~£326K recoverable revenue
- **1,482 Champions** averaging £8,295 LTV and purchasing 15x — highest priority for retention investment

## Data

UCI Online Retail II Dataset — ~1M transactions, Dec 2009 – Dec 2011, UK online retailer. Messy in instructive ways: 23% missing Customer IDs, returns as negative quantities, some zero-price records.

## Stack

Python, Pandas, Prophet, Scikit-learn, Streamlit

## How to run

```bash
python -m venv venv && source venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn prophet streamlit openpyxl
python analysis.py   # generates daily_revenue.csv and cleaned_transactions.csv
python rfm.py        # generates rfm.csv
streamlit run app.py
```

## Next steps
- Add product-level forecasting (which SKUs to stock up on)
- Incorporate promotional calendar as a Prophet regressor
- Build churn probability scoring on top of RFM
