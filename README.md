# Nassau Candy — Factory Reallocation & Shipping Optimization

## Run order (regenerates everything in artifacts/ from the raw CSV)
```
pip install -r requirements.txt
python 01_data_prep.py      # cleans data, builds distances & lead time
python 02_modeling.py       # trains & evaluates lead-time models
python 03_clustering.py     # clusters routes by performance
python 04_simulation.py     # scenario simulation + recommendations
streamlit run app.py        # launches the dashboard
```

Note: `01_data_prep.py` reads the raw CSV from
`/mnt/user-data/uploads/Nassau_Candy_Distributor__1_.csv` — update that path
to point at your local copy of the source file before running.

## Files
- `01_data_prep.py` … `04_simulation.py` — the analytical pipeline, run in order
- `state_centroids.py` — US state / Canadian province centroid lookup used for distance calc
- `app.py` — Streamlit dashboard (6 modules: Overview, Factory Optimization Simulator,
  What-If Scenario Analysis, Recommendation Dashboard, Risk & Impact Panel, Model Performance)
- `artifacts/` — all intermediate and final outputs (cleaned data, trained models,
  clustering results, simulation results, top recommendations)

## Key modeling assumption
The source file's `Order Date` / `Ship Date` fields are corrupted (multi-year
gaps unrelated to Ship Mode), so a synthetic-but-defensible lead time was
constructed from Ship Mode SLAs + distance. See the research paper and the
"Model Performance" tab in the dashboard for details.
