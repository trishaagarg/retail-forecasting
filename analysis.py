import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

daily = pd.read_csv('daily_revenue.csv', parse_dates=['Date'])
daily = daily[daily['Revenue'] > 0].sort_values('Date').reset_index(drop=True)

# Aggregate to WEEKLY
weekly = daily.set_index('Date').resample('W')['Revenue'].sum().reset_index()
weekly = weekly[weekly['Revenue'] > 0].reset_index(drop=True)
print("Weekly data points:", len(weekly))

split = int(len(weekly) * 0.8)
train = weekly[:split]
test = weekly[split:]
print(f"Train: {len(train)} weeks | Test: {len(test)} weeks")

def mape(actual, predicted):
    return np.mean(np.abs((actual - predicted) / actual)) * 100

# Baseline: 4-week MA
weekly['MA4'] = weekly['Revenue'].shift(1).rolling(4).mean()
test_ma = weekly[split:].dropna()
ma_mape = mape(test_ma['Revenue'], test_ma['MA4'])
print(f"\nBaseline MAPE: {ma_mape:.1f}%")

# Prophet
from prophet import Prophet
prophet_df = train[['Date','Revenue']].rename(columns={'Date':'ds','Revenue':'y'})
m = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False)
m.fit(prophet_df)
future = m.make_future_dataframe(periods=len(test), freq='W')
forecast = m.predict(future)
prophet_test = forecast.tail(len(test))
prophet_mape = mape(test['Revenue'].values, prophet_test['yhat'].values)
print(f"Prophet MAPE:  {prophet_mape:.1f}%")

# Plot
plt.figure(figsize=(12,5))
plt.plot(train['Date'], train['Revenue'], label='Train', color='steelblue')
plt.plot(test['Date'], test['Revenue'], label='Actual (Test)', color='black')
plt.plot(prophet_test['ds'].values, prophet_test['yhat'].values, label=f'Prophet (MAPE={prophet_mape:.1f}%)', color='tomato')
plt.plot(test_ma['Date'], test_ma['MA4'], label=f'MA4 Baseline (MAPE={ma_mape:.1f}%)', color='orange', linestyle='--')
plt.legend()
plt.title('Weekly Revenue Forecast: Prophet vs Baseline')
plt.tight_layout()
plt.savefig('forecast.png')
print("\nSaved: forecast.png")
print(f"\nProphet improvement: {ma_mape - prophet_mape:.1f} pp")
