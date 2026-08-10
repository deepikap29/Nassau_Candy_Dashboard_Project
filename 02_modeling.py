"""
Step 2: Predictive Modeling
Predict expected shipping lead time given Product, Origin Factory,
Destination Region, and Ship Mode.
"""
import pandas as pd
import numpy as np
import json
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

df = pd.read_csv('artifacts/transactions_clean.csv')

FEATURES_NUM = ['Ship_Distance_Miles', 'Units']
FEATURES_CAT = ['Ship Mode', 'Division', 'Region', 'Factory']
TARGET = 'Lead_Time_Days'

X = df[FEATURES_NUM + FEATURES_CAT]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pre = ColumnTransformer([
    ('num', StandardScaler(), FEATURES_NUM),
    ('cat', OneHotEncoder(handle_unknown='ignore'), FEATURES_CAT),
])

models = {
    'Linear Regression': LinearRegression(),
    'Random Forest': RandomForestRegressor(n_estimators=300, max_depth=12, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
}

results = {}
fitted = {}
for name, model in models.items():
    pipe = Pipeline([('pre', pre), ('model', model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results[name] = {'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'R2': round(r2, 4)}
    fitted[name] = pipe
    print(f"{name}: RMSE={rmse:.4f}  MAE={mae:.4f}  R2={r2:.4f}")

best_name = max(results, key=lambda k: results[k]['R2'])
print(f"\nBest model: {best_name}")

with open('artifacts/model_results.json', 'w') as f:
    json.dump({'results': results, 'best_model': best_name}, f, indent=2)

with open('artifacts/best_model.pkl', 'wb') as f:
    pickle.dump(fitted[best_name], f)

with open('artifacts/all_models.pkl', 'wb') as f:
    pickle.dump(fitted, f)

# Feature importance (best tree model, if applicable)
best_pipe = fitted[best_name]
try:
    ohe = best_pipe.named_steps['pre'].named_transformers_['cat']
    cat_names = list(ohe.get_feature_names_out(FEATURES_CAT))
    all_names = FEATURES_NUM + cat_names
    importances = best_pipe.named_steps['model'].feature_importances_
    fi = pd.DataFrame({'feature': all_names, 'importance': importances}).sort_values('importance', ascending=False)
    fi.to_csv('artifacts/feature_importance.csv', index=False)
    print(fi.head(10))
except Exception as e:
    print("No feature_importances_ for this model:", e)
