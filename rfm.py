import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('cleaned_transactions.csv', parse_dates=['InvoiceDate'])
df = df[df['Price'] > 0]
df['Revenue'] = df['Quantity'] * df['Price']

# Keep only rows with Customer ID
df = df.dropna(subset=['Customer ID'])
df['Customer ID'] = df['Customer ID'].astype(int)
snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
print("Snapshot date:", snapshot_date)
print("Unique customers:", df['Customer ID'].nunique())

# Compute RFM
rfm = df.groupby('Customer ID').agg(
    Recency=('InvoiceDate', lambda x: (snapshot_date - x.max()).days),
    Frequency=('Invoice', 'nunique'),
    Monetary=('Revenue', 'sum')
).reset_index()

# Score 1-5 (recency: lower is better so reverse)
rfm['R'] = pd.qcut(rfm['Recency'], 5, labels=[5,4,3,2,1]).astype(int)
rfm['F'] = pd.qcut(rfm['Frequency'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
rfm['M'] = pd.qcut(rfm['Monetary'].rank(method='first'), 5, labels=[1,2,3,4,5]).astype(int)
rfm['RFM_Score'] = rfm['R'].astype(str) + rfm['F'].astype(str) + rfm['M'].astype(str)

# Segment labels
def segment(row):
    r, f, m = row['R'], row['F'], row['M']
    if r >= 4 and f >= 4: return 'Champion'
    elif r >= 3 and f >= 3: return 'Loyal'
    elif r >= 4 and f <= 2: return 'New Customer'
    elif r <= 2 and f >= 3: return 'At Risk'
    elif r <= 2 and f <= 2: return 'Dormant'
    else: return 'Potential'

rfm['Segment'] = rfm.apply(segment, axis=1)

summary = rfm.groupby('Segment').agg(
    Count=('Customer ID','count'),
    Avg_Recency=('Recency','mean'),
    Avg_Frequency=('Frequency','mean'),
    Avg_Monetary=('Monetary','mean')
).round(1).sort_values('Count', ascending=False)

print("\n--- Segment Summary ---")
print(summary.to_string())

# Plot
colors = {'Champion':'#2ecc71','Loyal':'#3498db','New Customer':'#9b59b6',
          'At Risk':'#e67e22','Dormant':'#e74c3c','Potential':'#95a5a6'}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Scatter: Frequency vs Monetary
for seg, group in rfm.groupby('Segment'):
    axes[0].scatter(group['Frequency'], group['Monetary'],
                   label=seg, alpha=0.5, color=colors.get(seg,'gray'), s=20)
axes[0].set_xlabel('Frequency'); axes[0].set_ylabel('Monetary Value')
axes[0].set_title('Customer Segments: Frequency vs Monetary')
axes[0].legend(fontsize=8)

# Bar: segment counts
summary['Count'].plot(kind='bar', ax=axes[1], color=[colors.get(s,'gray') for s in summary.index])
axes[1].set_title('Customers per Segment')
axes[1].set_xlabel(''); axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('segments.png')
print("\nSaved: segments.png")

rfm.to_csv('rfm.csv', index=False)
print("Saved: rfm.csv")
