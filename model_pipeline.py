import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


def main() -> None:
  df = (
      pd.read_csv("syria_wheat_climate.csv")
      .dropna(subset=["yield_tonnes_ha"])
      .sort_values("harvest_year")
      .reset_index(drop=True)
  )

  feature_cols = [
      "precip_annual_mm",
      "precip_prev_annual_mm",
      "temp_nov_dec_c",
      "temp_jan_mar_c",
      "temp_apr_may_c",
      "temp_season_mean_c",
      "time_trend",
      "post_2011_crisis",
  ]

  X = df[feature_cols].to_numpy()
  y = df["yield_tonnes_ha"].to_numpy()

  split_idx = int(len(X) * 0.8)
  X_train, X_test = X[:split_idx], X[split_idx:]
  y_train, y_test = y[:split_idx], y[split_idx:]

  models = {
      "Baseline (Mean)": DummyRegressor(strategy="mean"),
      "Ridge": Ridge(alpha=1.0),
      "RandomForest": RandomForestRegressor(
          n_estimators=100,
          max_depth=4,
          min_samples_leaf=4,
          random_state=42,
          n_jobs=1,
      ),
  }

  tscv = TimeSeriesSplit(n_splits=3)

  for name, model in models.items():
    cv_maes = []
    for train_i, val_i in tscv.split(X_train):
      model.fit(X_train[train_i], y_train[train_i])
      pred = model.predict(X_train[val_i])
      cv_maes.append(mean_absolute_error(y_train[val_i], pred))

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(
        f"{name}: CV MAE={np.mean(cv_maes):.4f}, Test MAE={test_mae:.4f}, Test"
        f" RMSE={test_rmse:.4f}"
    )

  rf = models["RandomForest"]
  rf.fit(X_train, y_train)
  importances = pd.DataFrame(
      {"Feature": feature_cols, "Importance": rf.feature_importances_}
  ).sort_values("Importance", ascending=False)

  print("\nFeature Importance:")
  print(importances.to_string(index=False))


if name == "main":
  main()