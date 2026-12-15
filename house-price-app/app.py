import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="PropVal AI — Instant Home Valuation",
    page_icon="🏡",
    layout="wide",
)


@st.cache_resource
def load_bundle():
  return joblib.load("house-price-app/house_price_bundle.joblib")


bundle = load_bundle()
lr_model = bundle["lr_model"]
rf_model = bundle["rf_model"]
val_prices = bundle["val_prices"]
metrics = bundle["metrics"]

st.title("🏡 PropVal AI — Instant Residential Property Estimator")
st.caption(
    "Trained on the Ames Housing dataset • Comparing Linear Regression vs."
    " Random Forest Ensemble"
)

st.sidebar.header("Property Details")

preset = st.sidebar.selectbox(
    "Try a Sample Home Preset",
    [
        "Custom Input",
        "Starter Bungalow",
        "Suburban Family Home",
        "Luxury Estate",
    ],
)

defaults = {
    "Custom Input": (1800, 1050, 1150, 3, 2, 1),
    "Starter Bungalow": (1050, 750, 1050, 2, 1, 0),
    "Suburban Family Home": (2100, 1150, 1200, 3, 2, 1),
    "Luxury Estate": (3600, 1850, 1950, 4, 3, 1),
}[preset]

gr_liv = st.sidebar.slider(
    "Above-Ground Living Area (sq ft)", 400, 5000, defaults[0], step=25
)
bsmt = st.sidebar.slider(
    "Total Basement Area (sq ft)", 0, 3000, defaults[1], step=25
)
flr1 = st.sidebar.slider(
    "1st Floor Area (sq ft)", 400, 3000, defaults[2], step=25
)

col_a, col_b, col_c = st.sidebar.columns(3)
beds = col_a.number_input("Bedrooms", 0, 8, defaults[3])
fbath = col_b.number_input("Full Baths", 0, 4, defaults[4])
hbath = col_c.number_input("Half Baths", 0, 3, defaults[5])

input_df = pd.DataFrame([{
    "GrLivArea": gr_liv,
    "TotalBsmtSF": bsmt,
    "1stFlrSF": flr1,
    "BedroomAbvGr": beds,
    "FullBath": fbath,
    "HalfBath": hbath,
}])

rf_pred = rf_model.predict(input_df)[0]
lr_pred = lr_model.predict(input_df)[0]
price_per_sqft = rf_pred / max(gr_liv, 1)
percentile = (val_prices < rf_pred).mean() * 100

low_est = max(30000, rf_pred - metrics["rf_rmse"] * 0.65)
high_est = rf_pred + metrics["rf_rmse"] * 0.65

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "Estimated Market Value",
    f"${rf_pred:,.0f}",
    f"${rf_pred - lr_pred:+,.0f} vs. Linear",
)
m2.metric("Expected Price Range", f"${low_est/1000:,.0f}k – ${high_est/1000:,.0f}k")
m3.metric("Price per Sq Ft", f"${price_per_sqft:,.0f} / sq ft")
m4.metric(
    "Market Percentile",
    f"Top {100 - percentile:.0f}%"
    if percentile >= 50
    else f"Bottom {percentile:.0f}%",
)

st.divider()

left, right = st.columns([1.4, 1])

with left:
  st.subheader("Where This Home Sits in the Market")
  fig = go.Figure()
  fig.add_trace(
      go.Histogram(
          x=val_prices,
          nbinsx=28,
          name="Market Homes",
          marker_color="#94a3b8",
          opacity=0.75,
      )
  )
  fig.add_vline(
      x=rf_pred,
      line_width=3,
      line_dash="dash",
      line_color="#10b981",
      annotation_text=f"Your Home: ${rf_pred:,.0f}",
      annotation_position="top right",
  )
  fig.update_layout(
      xaxis_title="Sale Price ($)",
      yaxis_title="Number of Homes",
      height=340,
      margin=dict(l=20, r=20, t=35, b=20),
      showlegend=False,
  )
  st.plotly_chart(fig, use_container_width=True)

with right:
  st.subheader("Model Transparency")
  comp_df = pd.DataFrame({
      "Model": ["Random Forest (Primary)", "Linear Regression (Baseline)"],
      "Predicted Price": [f"${rf_pred:,.0f}", f"${lr_pred:,.0f}"],
      "Val RMSE": [
          f"${metrics['rf_rmse']:,.0f}",
          f"${metrics['lr_rmse']:,.0f}",
      ],
      "R² Score": [f"{metrics['rf_r2']:.2f}", f"{metrics['lr_r2']:.2f}"],
  })
  st.dataframe(comp_df, hide_index=True, use_container_width=True)
  st.info(
      "**Why Random Forest is primary:** Non-linear tree ensembles capture"
      " diminishing returns and luxury square-footage jumps better than a"
      " single straight line, cutting validation RMSE by **$7,287**."
  )
