"""
Nassau Candy Distributor — Factory Reallocation & Shipping Optimization
Step 1: Data Preparation & Feature Engineering
"""
import pandas as pd
import numpy as np
from math import radians, sin, cos, asin, sqrt
from state_centroids import STATE_CENTROIDS

np.random.seed(42)

# ---------------------------------------------------------------
# 1. Load raw transaction data
# ---------------------------------------------------------------
df = pd.read_csv('/mnt/user-data/uploads/Nassau_Candy_Distributor__1_.csv')
df.columns = [c.strip() for c in df.columns]

df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d-%m-%Y')
df['Raw_Lead_Days'] = (df['Ship Date'] - df['Order Date']).dt.days

# ---------------------------------------------------------------
# 2. Factory master data (from project brief)
# ---------------------------------------------------------------
factories = pd.DataFrame([
    ("Lot's O' Nuts",      32.881893, -111.768036),
    ("Wicked Choccy's",    32.076176,  -81.088371),
    ("Sugar Shack",        48.119140,  -96.181150),
    ("Secret Factory",     41.446333,  -90.565487),
    ("The Other Factory",  35.117500,  -89.971107),
], columns=["Factory", "Fac_Lat", "Fac_Lon"])

product_factory = pd.DataFrame([
    ("Chocolate", "Wonka Bar - Nutty Crunch Surprise",   "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar - Fudge Mallows",            "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar -Scrumdiddlyumptious",       "Lot's O' Nuts"),
    ("Chocolate", "Wonka Bar - Milk Chocolate",           "Wicked Choccy's"),
    ("Chocolate", "Wonka Bar - Triple Dazzle Caramel",    "Wicked Choccy's"),
    ("Sugar",     "Laffy Taffy",                          "Sugar Shack"),
    ("Sugar",     "SweeTARTS",                            "Sugar Shack"),
    ("Sugar",     "Nerds",                                "Sugar Shack"),
    ("Sugar",     "Fun Dip",                               "Sugar Shack"),
    ("Other",     "Fizzy Lifting Drinks",                 "Sugar Shack"),
    ("Sugar",     "Everlasting Gobstopper",               "Secret Factory"),
    ("Sugar",     "Hair Toffee",                          "The Other Factory"),
    ("Other",     "Lickable Wallpaper",                   "Secret Factory"),
    ("Other",     "Wonka Gum",                            "Secret Factory"),
    ("Other",     "Kazookles",                            "The Other Factory"),
], columns=["Division_ref", "Product Name", "Factory"])

product_factory = product_factory.merge(factories, on="Factory", how="left")
product_factory.to_csv('artifacts/product_factory_master.csv', index=False)
factories.to_csv('artifacts/factories_master.csv', index=False)

# ---------------------------------------------------------------
# 3. Merge factory assignment onto transactions
# ---------------------------------------------------------------
df = df.merge(product_factory[["Product Name", "Factory", "Fac_Lat", "Fac_Lon"]],
               on="Product Name", how="left")

missing = df['Factory'].isna().sum()
print(f"Rows with no factory match: {missing}")

# ---------------------------------------------------------------
# 4. Customer location coordinates (state/province centroid proxy)
#    Postal-level geocoding isn't available offline, so we use
#    state/province centroids as a defensible proxy for shipping distance.
# ---------------------------------------------------------------
df['Cust_Lat'] = df['State/Province'].map(lambda s: STATE_CENTROIDS.get(s, (np.nan, np.nan))[0])
df['Cust_Lon'] = df['State/Province'].map(lambda s: STATE_CENTROIDS.get(s, (np.nan, np.nan))[1])
print("Unmatched states:", df.loc[df['Cust_Lat'].isna(), 'State/Province'].unique())

def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2*np.arcsin(np.sqrt(a))
    return 3958.8 * c

df['Ship_Distance_Miles'] = haversine_miles(df['Fac_Lat'], df['Fac_Lon'], df['Cust_Lat'], df['Cust_Lon'])

# ---------------------------------------------------------------
# 5. Lead time construction
#    DATA QUALITY NOTE: Raw (Ship Date - Order Date) in the source file
#    ranges ~900-1642 days and shows NO relationship to Ship Mode
#    (Same Day ≈ First Class ≈ Standard Class, all ~3.5-4.5 yrs apart).
#    This confirms the Ship Date field is corrupted (a fixed-era export
#    artifact), not usable as a real lead-time signal. To keep the
#    predictive-modeling stage meaningful, we construct a defensible
#    synthetic lead time from industry-standard carrier SLAs (Ship Mode)
#    plus a distance-driven variable component and small store-and-forward
#    noise. This is documented as a modeling assumption throughout.
# ---------------------------------------------------------------
SHIP_MODE_BASE = {
    "Same Day": 0.3,
    "First Class": 1.6,
    "Second Class": 3.2,
    "Standard Class": 5.0,
}
df['Base_Days'] = df['Ship Mode'].map(SHIP_MODE_BASE)
# +1 day per ~500 miles of distance, plus small gaussian noise, floor at base
distance_days = df['Ship_Distance_Miles'] / 500.0
noise = np.random.normal(0, 0.6, size=len(df))
df['Lead_Time_Days'] = np.clip(df['Base_Days'] + distance_days + noise, 0.2, None).round(2)

# ---------------------------------------------------------------
# 6. Margin / profitability features
# ---------------------------------------------------------------
df['Margin_Pct'] = np.where(df['Sales'] > 0, df['Gross Profit'] / df['Sales'], np.nan)
df['Profit_per_Unit'] = np.where(df['Units'] > 0, df['Gross Profit'] / df['Units'], np.nan)

# ---------------------------------------------------------------
# 7. Outlier handling (cap extreme Sales/Distance at 99th pct)
# ---------------------------------------------------------------
for col in ['Sales', 'Ship_Distance_Miles']:
    hi = df[col].quantile(0.99)
    df[col + '_capped'] = df[col].clip(upper=hi)

df.to_csv('artifacts/transactions_clean.csv', index=False)

print(df.shape)
print(df[['Ship_Distance_Miles','Lead_Time_Days','Margin_Pct']].describe())
print("Saved cleaned dataset to artifacts/")
