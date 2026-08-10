"""
Step 3: Route & Product Clustering
Cluster Region x Product (route) combinations by performance similarity
to identify consistently slow routes and congested region-product pairs.
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

df = pd.read_csv('artifacts/transactions_clean.csv')

route = df.groupby(['Region', 'Product Name', 'Factory'], as_index=False).agg(
    Orders=('Order ID', 'count'),
    Avg_Lead_Time=('Lead_Time_Days', 'mean'),
    Avg_Distance=('Ship_Distance_Miles', 'mean'),
    Avg_Margin=('Margin_Pct', 'mean'),
    Total_Sales=('Sales', 'sum'),
    Total_Gross_Profit=('Gross Profit', 'sum'),
)

feat_cols = ['Avg_Lead_Time', 'Avg_Distance', 'Avg_Margin']
X = StandardScaler().fit_transform(route[feat_cols])

# choose k via simple inertia elbow check (k=4 balances interpretability)
k = 4
km = KMeans(n_clusters=k, random_state=42, n_init=10)
route['Cluster'] = km.fit_predict(X)

# Label clusters relative to the overall (all-route) median, not just
# rank among the 4 centroids, so labels reflect real business risk.
overall_lead_med = route['Avg_Lead_Time'].median()
overall_margin_med = route['Avg_Margin'].median()
centroid_df = route.groupby('Cluster')[feat_cols].mean()
labels = {}
for c in centroid_df.index:
    slow = centroid_df.loc[c, 'Avg_Lead_Time'] > overall_lead_med
    low_margin = centroid_df.loc[c, 'Avg_Margin'] < overall_margin_med
    if slow and low_margin:
        labels[c] = 'Congested / Low-Margin (High Risk)'
    elif slow:
        labels[c] = 'Consistently Slow'
    elif low_margin:
        labels[c] = 'Low-Margin (Efficient shipping)'
    else:
        labels[c] = 'Healthy Route'
route['Cluster_Label'] = route['Cluster'].map(labels)

route = route.sort_values(['Cluster', 'Avg_Lead_Time'], ascending=[True, False])
route.to_csv('artifacts/route_clusters.csv', index=False)

print(route.groupby('Cluster_Label').agg(
    routes=('Region', 'count'), avg_lead=('Avg_Lead_Time', 'mean'),
    avg_margin=('Avg_Margin', 'mean'), total_orders=('Orders', 'sum')
))
print("\nTop 10 highest-risk routes:")
print(route[route['Cluster_Label'] == 'Congested / Low-Margin (High Risk)']
      .sort_values('Total_Sales', ascending=False).head(10)
      [['Region', 'Product Name', 'Factory', 'Avg_Lead_Time', 'Avg_Margin', 'Orders']])
