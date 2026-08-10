"""
Nassau Candy Distributor
Factory Reallocation & Shipping Optimization Recommendation System
Streamlit Dashboard
"""
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Nassau Candy | Factory Optimization", layout="wide", page_icon="🍬")

# ---------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv('artifacts/transactions_clean.csv')
    factories = pd.read_csv('artifacts/factories_master.csv')
    route = pd.read_csv('artifacts/route_clusters.csv')
    sim = pd.read_csv('artifacts/scenario_simulation.csv')
    top_reco = pd.read_csv('artifacts/top_recommendations.csv')
    with open('artifacts/model_results.json') as f:
        model_results = json.load(f)
    fi = pd.read_csv('artifacts/feature_importance.csv')
    return df, factories, route, sim, top_reco, model_results, fi

df, factories, route, sim, top_reco, model_results, fi = load_data()

PRIMARY = "#7B2CBF"
ACCENT = "#F72585"

# ---------------------------------------------------------------
# Sidebar — global controls
# ---------------------------------------------------------------
st.sidebar.title("🍬 Nassau Candy")
st.sidebar.caption("Factory Reallocation & Shipping Optimization")

page = st.sidebar.radio("Dashboard", [
    "Overview",
    "Factory Optimization Simulator",
    "What-If Scenario Analysis",
    "Recommendation Dashboard",
    "Risk & Impact Panel",
    "Model Performance",
])

st.sidebar.markdown("---")
st.sidebar.subheader("Filters")
region_filter = st.sidebar.multiselect("Region", sorted(df['Region'].unique()), default=sorted(df['Region'].unique()))
product_filter = st.sidebar.multiselect("Product", sorted(df['Product Name'].unique()), default=[])
mode_filter = st.sidebar.multiselect("Ship Mode", sorted(df['Ship Mode'].unique()), default=sorted(df['Ship Mode'].unique()))

st.sidebar.markdown("---")
priority = st.sidebar.slider("Optimization priority: Speed ⟷ Profit", 0, 100, 50,
                              help="0 = optimize purely for lead-time reduction, 100 = optimize purely for profit impact")
w_speed = (100 - priority) / 100
w_profit = priority / 100
w_conf = 0.1
w_speed *= (1 - w_conf)
w_profit *= (1 - w_conf)

def rescore(row):
    speed_term = np.clip(row['Lead_Time_Reduction_Pct'] / 20, -1, 1)
    profit_term = np.clip(row['Est_Profit_Impact_per_Order'] / (abs(row['Avg_Gross_Profit']) + 1e-6), -1, 1)
    return w_speed * speed_term + w_profit * profit_term + w_conf * row['Scenario_Confidence']

sim_scored = sim.copy()
sim_scored['User_Score'] = sim_scored.apply(rescore, axis=1)

filt = df.copy()
if region_filter:
    filt = filt[filt['Region'].isin(region_filter)]
if product_filter:
    filt = filt[filt['Product Name'].isin(product_filter)]
if mode_filter:
    filt = filt[filt['Ship Mode'].isin(mode_filter)]

# =================================================================
# OVERVIEW
# =================================================================
if page == "Overview":
    st.title("Factory Reallocation & Shipping Optimization")
    st.caption("Decision-intelligence system for product-to-factory assignment across Nassau Candy's distribution network")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Orders", f"{filt.shape[0]:,}")
    c2.metric("Total Sales", f"${filt['Sales'].sum():,.0f}")
    c3.metric("Avg Lead Time", f"{filt['Lead_Time_Days'].mean():.2f} days")
    c4.metric("Avg Margin", f"{filt['Margin_Pct'].mean()*100:.1f}%")

    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(filt.groupby('Region', as_index=False)['Lead_Time_Days'].mean(),
                      x='Region', y='Lead_Time_Days', title="Average Lead Time by Region",
                      color_discrete_sequence=[PRIMARY])
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(filt.groupby('Factory', as_index=False)['Margin_Pct'].mean(),
                      x='Factory', y='Margin_Pct', title="Average Margin by Factory",
                      color_discrete_sequence=[ACCENT])
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Factory Network Map")
    fig = go.Figure()
    fig.add_trace(go.Scattergeo(
        lon=factories['Fac_Lon'], lat=factories['Fac_Lat'], text=factories['Factory'],
        mode='markers+text', textposition='top center',
        marker=dict(size=14, color=PRIMARY, symbol='star')))
    fig.update_layout(geo=dict(scope='north america', showland=True, landcolor='rgb(240,240,240)'),
                       height=450, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Route Health Overview")
    cluster_summary = route.groupby('Cluster_Label', as_index=False).agg(
        Routes=('Region', 'count'), Avg_Lead_Time=('Avg_Lead_Time', 'mean'),
        Avg_Margin=('Avg_Margin', 'mean'), Orders=('Orders', 'sum'))
    st.dataframe(cluster_summary, use_container_width=True, hide_index=True)

# =================================================================
# FACTORY OPTIMIZATION SIMULATOR
# =================================================================
elif page == "Factory Optimization Simulator":
    st.title("Factory Optimization Simulator")
    st.caption("Select a product to see predicted shipping performance across every factory")

    product = st.selectbox("Product", sorted(df['Product Name'].unique()))
    region_sel = st.selectbox("Region", sorted(df['Region'].unique()))

    subset = sim_scored[(sim_scored['Product Name'] == product) & (sim_scored['Region'] == region_sel)]
    if subset.empty:
        st.warning("No simulation rows for this combination.")
    else:
        current_factory = subset['Current_Factory'].iloc[0]
        st.info(f"Currently produced at **{current_factory}**")

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(subset.sort_values('Predicted_Lead_Time'), x='Candidate_Factory', y='Predicted_Lead_Time',
                          title="Predicted Lead Time by Factory (days)",
                          color=subset['Candidate_Factory'] == current_factory,
                          color_discrete_map={True: ACCENT, False: PRIMARY})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        with col2:
            fig = px.bar(subset.sort_values('Est_Annual_Profit_Impact'), x='Candidate_Factory', y='Est_Annual_Profit_Impact',
                          title="Estimated Annual Profit Impact ($) vs Current",
                          color=subset['Candidate_Factory'] == current_factory,
                          color_discrete_map={True: ACCENT, False: PRIMARY})
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        st.dataframe(
            subset[['Candidate_Factory', 'Ship_Distance_Miles', 'Predicted_Lead_Time', 'Lead_Time_Reduction_Pct',
                    'Est_Annual_Profit_Impact', 'Scenario_Confidence', 'User_Score']]
            .sort_values('User_Score', ascending=False).round(2),
            use_container_width=True, hide_index=True)

# =================================================================
# WHAT-IF SCENARIO ANALYSIS
# =================================================================
elif page == "What-If Scenario Analysis":
    st.title("What-If Scenario Analysis")
    st.caption("Compare current vs recommended factory assignment")

    product = st.selectbox("Product", sorted(df['Product Name'].unique()), key="whatif_prod")
    region_sel = st.selectbox("Region", sorted(df['Region'].unique()), key="whatif_region")

    subset = sim_scored[(sim_scored['Product Name'] == product) & (sim_scored['Region'] == region_sel)]
    if subset.empty:
        st.warning("No simulation rows for this combination.")
    else:
        current_factory = subset['Current_Factory'].iloc[0]
        current_row = subset[subset['Candidate_Factory'] == current_factory].iloc[0]
        best_alt = subset[subset['Candidate_Factory'] != current_factory].sort_values('User_Score', ascending=False).iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("Current Factory", current_factory)
        c2.metric("Recommended Factory", best_alt['Candidate_Factory'],
                   delta=f"{best_alt['Lead_Time_Reduction_Pct']:.1f}% faster" if best_alt['Lead_Time_Reduction_Pct'] > 0 else f"{best_alt['Lead_Time_Reduction_Pct']:.1f}% slower")
        c3.metric("Est. Annual Profit Impact", f"${best_alt['Est_Annual_Profit_Impact']:,.0f}")

        compare_df = pd.DataFrame({
            'Metric': ['Lead Time (days)', 'Distance (miles)', 'Scenario Confidence'],
            'Current': [current_row['Predicted_Lead_Time'], current_row['Ship_Distance_Miles'], current_row['Scenario_Confidence']],
            'Recommended': [best_alt['Predicted_Lead_Time'], best_alt['Ship_Distance_Miles'], best_alt['Scenario_Confidence']],
        })
        fig = go.Figure()
        fig.add_trace(go.Bar(name='Current', x=compare_df['Metric'], y=compare_df['Current'], marker_color=PRIMARY))
        fig.add_trace(go.Bar(name='Recommended', x=compare_df['Metric'], y=compare_df['Recommended'], marker_color=ACCENT))
        fig.update_layout(barmode='group', title="Current vs Recommended")
        st.plotly_chart(fig, use_container_width=True)

        st.dataframe(compare_df.round(2), use_container_width=True, hide_index=True)

# =================================================================
# RECOMMENDATION DASHBOARD
# =================================================================
elif page == "Recommendation Dashboard":
    st.title("Recommendation Dashboard")
    st.caption("Ranked factory reassignment suggestions and expected efficiency gains")

    reco = sim_scored[sim_scored['Candidate_Factory'] != sim_scored['Current_Factory']].copy()
    reco = reco.sort_values('User_Score', ascending=False)
    top = reco.groupby(['Product Name', 'Region'], as_index=False).first().sort_values('User_Score', ascending=False)

    n = st.slider("Show top N recommendations", 5, min(50, len(top)), 15)
    show = top.head(n)[['Product Name', 'Region', 'Current_Factory', 'Candidate_Factory',
                          'Lead_Time_Reduction_Pct', 'Est_Annual_Profit_Impact', 'Scenario_Confidence', 'User_Score']]
    show.columns = ['Product', 'Region', 'Current Factory', 'Recommended Factory',
                     'Lead-Time Reduction (%)', 'Est. Annual Profit Impact ($)', 'Confidence', 'Score']
    st.dataframe(show.round(2), use_container_width=True, hide_index=True)

    fig = px.bar(show.head(10), x='Score', y='Product', orientation='h', color='Recommended Factory',
                  title="Top 10 Recommendations by Optimization Score")
    st.plotly_chart(fig, use_container_width=True)

    st.download_button("Download full recommendation list (CSV)",
                        top.to_csv(index=False), "nassau_recommendations.csv", "text/csv")

# =================================================================
# RISK & IMPACT PANEL
# =================================================================
elif page == "Risk & Impact Panel":
    st.title("Risk & Impact Panel")
    st.caption("Profit impact alerts and high-risk reassignment warnings")

    reco = sim_scored[sim_scored['Candidate_Factory'] != sim_scored['Current_Factory']].copy()

    risky = reco[(reco['Est_Annual_Profit_Impact'] < 0) | (reco['Scenario_Confidence'] < 0.3)]
    st.subheader(f"⚠️ {risky.shape[0]} high-risk reassignment scenarios flagged")
    st.caption("Flagged when estimated profit impact is negative OR scenario confidence < 30%")
    st.dataframe(
        risky[['Product Name', 'Region', 'Current_Factory', 'Candidate_Factory',
               'Est_Annual_Profit_Impact', 'Scenario_Confidence', 'Lead_Time_Reduction_Pct']]
        .sort_values('Est_Annual_Profit_Impact').round(2),
        use_container_width=True, hide_index=True)

    st.subheader("High-Risk Current Routes (from clustering)")
    risk_routes = route[route['Cluster_Label'] == 'Congested / Low-Margin (High Risk)']
    st.dataframe(risk_routes[['Region', 'Product Name', 'Factory', 'Avg_Lead_Time', 'Avg_Margin', 'Orders', 'Total_Sales']]
                 .sort_values('Total_Sales', ascending=False).round(2), use_container_width=True, hide_index=True)

    fig = px.scatter(route, x='Avg_Lead_Time', y='Avg_Margin', size='Total_Sales', color='Cluster_Label',
                      hover_data=['Product Name', 'Region', 'Factory'],
                      title="Route Risk Map: Lead Time vs Margin (bubble size = total sales)")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

# =================================================================
# MODEL PERFORMANCE
# =================================================================
elif page == "Model Performance":
    st.title("Predictive Model Performance")
    st.caption("Lead-time prediction models — accuracy and interpretability")

    res_df = pd.DataFrame(model_results['results']).T.reset_index().rename(columns={'index': 'Model'})
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.success(f"Best-performing model: **{model_results['best_model']}**")

    fig = px.bar(res_df, x='Model', y='R2', title="R² by Model", color_discrete_sequence=[PRIMARY])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Top Predictive Signals")
    st.dataframe(fi.head(10), use_container_width=True, hide_index=True)

    with st.expander("Data quality note: synthetic lead-time construction"):
        st.markdown("""
        The raw `Order Date` / `Ship Date` fields in the source export are **not usable
        as a real lead-time signal** — the difference ranges from ~900 to ~1,642 days
        and shows no relationship to Ship Mode (Same Day and Standard Class average
        the same multi-year gap), indicating a corrupted/artifact date field.

        To keep the predictive-modeling stage meaningful, this system constructs a
        **synthetic-but-defensible lead time** from industry-standard carrier
        service levels (Ship Mode) plus a distance-driven component and small
        noise. This is documented as a modeling assumption; if accurate shipment
        dates become available, the model should be retrained on real values.
        """)

st.sidebar.markdown("---")
st.sidebar.caption("Unified Mentor · Nassau Candy Distributor Decision Intelligence Project")
