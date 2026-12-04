import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import streamlit as st

st.set_page_config(
    page_title="SWCI — Syria Wheat Climate Intelligence", layout="centered"
)
st.title("SWCI: Syria Wheat Climate Intelligence")
st.caption(
    "Frontier Tech Leaders (FTL) Syria — AI for Climate | Group 13 Prototype"
)


@st.cache_data
def load_data(path: str = "syria_wheat_climate.csv") -> pd.DataFrame:
  df = pd.read_csv(path)
  return (
      df.dropna(subset=["yield_tonnes_ha"])
      .sort_values("harvest_year")
      .reset_index(drop=True)
  )


@st.cache_resource
def train_model(df: pd.DataFrame):
  feature_cols = ["precip_annual_mm", "temp_jan_mar_c", "time_trend"]
  X = df[feature_cols].to_numpy()
  y = df["yield_tonnes_ha"].to_numpy()
  model = RandomForestRegressor(
      n_estimators=100,
      max_depth=4,
      min_samples_leaf=4,
      random_state=42,
      n_jobs=1,
  )
  model.fit(X, y)
  return model, feature_cols


df = load_data()

st.subheader("Historical Wheat Yield (tonnes/ha)")
st.line_chart(df.set_index("harvest_year")["yield_tonnes_ha"])

st.subheader("Yield Estimation (Interactive Scenario)")
st.caption(
    "Statistical climate-conditioned estimate only. Non-climatic factors"
    " (irrigation, agricultural inputs, post-2011 constraints) also affect"
    " yield."
)

precip = st.slider(
    "Annual Precipitation (mm)",
    min_value=100.0,
    max_value=400.0,
    value=220.0,
    step=5.0,
)
temp = st.slider(
    "Jan–Mar Mean Temperature (°C)",
    min_value=5.0,
    max_value=13.0,
    value=9.5,
    step=0.1,
)

model, _ = train_model(df)
latest_trend = float(df["time_trend"].max())
prediction = float(model.predict([[precip, temp, latest_trend]])[0])

st.metric("Estimated Wheat Yield (t/ha)", f"{prediction:.3f}")
st.warning(
    "⚠️ Prototype trained on historical national data (1962–2024). Intended"
    " for exploratory demonstration only, not for policy decisions."
)