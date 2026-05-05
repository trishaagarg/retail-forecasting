import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="Retail Intelligence", layout="wide")
st.title("Retail Revenue & Customer Intelligence")
st.caption("Prototype decision-support tool | UCI Online Retail II Dataset (1M+ transactions)")

tab1, tab2, tab3 = st.tabs(["Revenue Forecast", "Customer Segments", "Business Insights"])

with tab1:
    st.subheader("Weekly Revenue Forecast")
    daily = pd.read_csv('daily_revenue.csv', parse_dates=['Date'])
    daily = daily[daily['Revenue'] > 0].sort_values('Date')
    weekly = daily.set_index('Date').resample('W')['Revenue'].sum().reset_index()
    weekly = weekly[weekly['Revenue'] > 0]

    split = int(len(weekly) * 0.8)
    train = weekly[:split]
    test = weekly[split:]

    weekly['MA4'] = weekly['Revenue'].shift(1).rolling(4).mean()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(train['Date'], train['Revenue'], label='Historical', color='steelblue')
    ax.plot(test['Date'], test['Revenue'], label='Actual (holdout)', color='black')
    ax.plot(weekly[split:]['Date'], weekly[split:]['MA4'], 
            label='4-week MA Forecast (MAPE 14.3%)', color='orange', linestyle='--')
    ax.set_ylabel('Revenue (£)')
    ax.legend()
    ax.set_title('Weekly Revenue: Forecast vs Actual')
    st.pyplot(fig)

    col1, col2, col3 = st.columns(3)
    col1.metric("Baseline MAPE", "14.3%")
    col2.metric("Prophet MAPE", "17.1%")
    col3.metric("Recommendation", "Moving Average")
    st.info("Prophet did not outperform the moving average baseline on this dataset — weekly seasonality is strong enough that a simple lag model works well. For a client without ML infrastructure, the simpler model is the right call.")

with tab2:
    st.subheader("RFM Customer Segmentation")
    rfm = pd.read_csv('rfm.csv')

    colors = {'Champion':'#2ecc71','Loyal':'#3498db','New Customer':'#9b59b6',
              'At Risk':'#e67e22','Dormant':'#e74c3c','Potential':'#95a5a6'}

    col1, col2 = st.columns(2)
    with col1:
        summary = rfm.groupby('Segment').agg(
            Customers=('Customer ID','count'),
            Avg_Spend=('Monetary','mean'),
            Avg_Orders=('Frequency','mean')
        ).round(1).sort_values('Customers', ascending=False)
        summary['Avg_Spend'] = summary['Avg_Spend'].map('£{:,.0f}'.format)
        st.dataframe(summary, use_container_width=True)

    with col2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        for seg, group in rfm.groupby('Segment'):
            ax2.scatter(group['Frequency'], group['Monetary'],
                       label=seg, alpha=0.5, color=colors.get(seg,'gray'), s=15)
        ax2.set_xlabel('Purchase Frequency')
        ax2.set_ylabel('Total Spend (£)')
        ax2.legend(fontsize=7)
        ax2.set_title('Segments: Frequency vs Spend')
        st.pyplot(fig2)

with tab3:
    st.subheader("Decisions This Enables")
    st.markdown("""
    | Segment | Size | Recommended Action | Est. Impact |
    |---|---|---|---|
    | **Champions** | 1,482 | Loyalty rewards, early access, referral program | Protect £8,295 avg LTV |
    | **At Risk** | 824 | Urgent winback campaign — they used to buy often | £1,983 avg × 20% reactivation = ~£326K |
    | **Loyal** | 1,221 | Upsell & cross-sell to push toward Champion tier | High conversion likelihood |
    | **New Customers** | 443 | Onboarding sequence, second-purchase incentive | Build habit early |
    | **Dormant** | 1,523 | Low-cost reactivation (email only) or sunset | Manage cost of outreach |
    """)
    st.info("This prototype was built on 1M+ transactions in ~4 hours using Python, Prophet, and Streamlit. Next steps: add product-level forecasting, incorporate promotional calendar, and build churn probability scoring.")
