"""
Step 4: Scenario Simulation Engine + Optimization & Recommendation Logic

For each Product x Region combination, simulate assignment to every
alternate factory, predict the resulting lead time with the trained
model, and estimate the shipping-cost / profit impact of the distance
change. Rank alternatives by a blended score of lead-time reduction,
profit impact, and confidence, then emit top-N recommendations.
"""
import pandas as pd
import numpy as np
import pickle
from math import radians

df = pd.read_csv('artifacts/transactions_clean.csv')
factories = pd.read_csv('artifacts/factories_master.csv')

with open('artifacts/best_model.pkl', 'rb') as f:
    model = pickle.load(f)

# Reference: mode mix + typical units per region-product, used to build
# representative "what-if" rows for prediction.
agg = df.groupby(['Product Name', 'Division', 'Region'], as_index=False).agg(
    Units=('Units', 'mean'),
    Ship_Mode=('Ship Mode', lambda s: s.mode()[0]),
    Cust_Lat=('Cust_Lat', 'mean'),
    Cust_Lon=('Cust_Lon', 'mean'),
    Current_Factory=('Factory', 'first'),
    Orders=('Order ID', 'count'),
    Avg_Sales=('Sales', 'mean'),
    Avg_Gross_Profit=('Gross Profit', 'mean'),
    Avg_Margin=('Margin_Pct', 'mean'),
    Avg_Cost=('Cost', 'mean'),
    Current_Lead_Time=('Lead_Time_Days', 'mean'),
    Current_Distance=('Ship_Distance_Miles', 'mean'),
)

def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))
    return 3958.8 * c

# Assumption: incremental shipping cost ≈ $0.0018 per mile per unit
# (small parcel LTL benchmark), used to translate distance deltas into
# an estimated profit impact per average order.
SHIP_COST_PER_MILE_PER_UNIT = 0.0018

rows = []
for _, r in agg.iterrows():
    for _, fac in factories.iterrows():
        dist = haversine_miles(fac['Fac_Lat'], fac['Fac_Lon'], r['Cust_Lat'], r['Cust_Lon'])
        rows.append({
            'Product Name': r['Product Name'], 'Division': r['Division'], 'Region': r['Region'],
            'Current_Factory': r['Current_Factory'], 'Candidate_Factory': fac['Factory'],
            'Units': r['Units'], 'Ship Mode': r['Ship_Mode'],
            'Ship_Distance_Miles': dist, 'Factory': fac['Factory'],
            'Orders': r['Orders'], 'Avg_Sales': r['Avg_Sales'],
            'Avg_Gross_Profit': r['Avg_Gross_Profit'], 'Avg_Margin': r['Avg_Margin'],
            'Avg_Cost': r['Avg_Cost'], 'Current_Lead_Time': r['Current_Lead_Time'],
            'Current_Distance': r['Current_Distance'],
        })

sim = pd.DataFrame(rows)

X_sim = sim[['Ship_Distance_Miles', 'Units', 'Ship Mode', 'Division', 'Region', 'Factory']]
sim['Predicted_Lead_Time'] = model.predict(X_sim)

# Profit impact: change in shipping cost vs current, translated to $/order
sim['Distance_Delta_Miles'] = sim['Ship_Distance_Miles'] - sim['Current_Distance']
sim['Shipping_Cost_Delta'] = sim['Distance_Delta_Miles'] * sim['Units'] * SHIP_COST_PER_MILE_PER_UNIT
sim['Est_Profit_Impact_per_Order'] = -sim['Shipping_Cost_Delta']
sim['Est_Annual_Profit_Impact'] = sim['Est_Profit_Impact_per_Order'] * sim['Orders']

sim['Lead_Time_Delta'] = sim['Predicted_Lead_Time'] - sim['Current_Lead_Time']
sim['Lead_Time_Reduction_Pct'] = -sim['Lead_Time_Delta'] / sim['Current_Lead_Time'] * 100

# Confidence: higher when candidate is close to the training data's
# typical distance range (simple, transparent heuristic — not a black box)
dist_p10, dist_p90 = df['Ship_Distance_Miles'].quantile([0.1, 0.9])
sim['Scenario_Confidence'] = np.clip(
    1 - (np.abs(sim['Ship_Distance_Miles'] - df['Ship_Distance_Miles'].median()) /
         (dist_p90 - dist_p10)), 0.05, 0.99).round(3)

# ---------------------------------------------------------------
# Optimization score: blend of lead time reduction, profit impact,
# and confidence. Weights are adjustable (exposed in the dashboard's
# speed-vs-profit slider).
# ---------------------------------------------------------------
def blended_score(row, w_speed=0.5, w_profit=0.4, w_conf=0.1):
    # normalize lead-time reduction pct roughly to [-1,1] via /20
    speed_term = np.clip(row['Lead_Time_Reduction_Pct'] / 20, -1, 1)
    profit_term = np.clip(row['Est_Profit_Impact_per_Order'] / (abs(row['Avg_Gross_Profit']) + 1e-6), -1, 1)
    return w_speed * speed_term + w_profit * profit_term + w_conf * row['Scenario_Confidence']

sim['Optimization_Score'] = sim.apply(blended_score, axis=1)

sim_out = sim.drop(columns=['Factory'])
sim_out.to_csv('artifacts/scenario_simulation.csv', index=False)

# ---------------------------------------------------------------
# Top-N recommendations: best alternate (non-current) factory per
# Product x Region, ranked by Optimization_Score
# ---------------------------------------------------------------
alt = sim_out[sim_out['Candidate_Factory'] != sim_out['Current_Factory']].copy()
alt = alt.sort_values('Optimization_Score', ascending=False)
top_reco = alt.groupby(['Product Name', 'Region'], as_index=False).first()
top_reco = top_reco.sort_values('Optimization_Score', ascending=False)
top_reco.to_csv('artifacts/top_recommendations.csv', index=False)

print(f"Simulated {len(sim_out)} scenarios across {agg.shape[0]} product-region combinations x {len(factories)} factories")
print("\nTop 10 reassignment recommendations:")
cols = ['Product Name', 'Region', 'Current_Factory', 'Candidate_Factory',
        'Lead_Time_Reduction_Pct', 'Est_Annual_Profit_Impact', 'Scenario_Confidence', 'Optimization_Score']
print(top_reco[cols].head(10).to_string(index=False))
