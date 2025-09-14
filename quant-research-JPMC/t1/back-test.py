# Backtesting utilities for time series models

import pandas as pd
import numpy as np
from sarmia import sarima
from linear_regression import LinearTimeSeries
from polynomial_regression import PolynomialTimeSeries


def backtest_model(model, fit_func, predict_func, df, train_ratio=0.8, model_name="Model"):
	n = len(df)
	train_size = int(n * train_ratio)
	train_df = df.iloc[:train_size]
	test_df = df.iloc[train_size:]
	fit_func(model, train_df)
	start_date = test_df.index[0]
	end_date = test_df.index[-1]
	forecast_df = predict_func(model, start_date, end_date)
	y_true = test_df['Prices'].values
	y_pred = forecast_df.loc[test_df.index, 'Prices'].values
	mae = np.mean(np.abs(y_true - y_pred))
	rmse = np.sqrt(np.mean((y_true - y_pred)**2))
	print(f"{model_name} Backtest MAE: {mae:.4f}, RMSE: {rmse:.4f}")
	return mae, rmse, y_true, y_pred


# Example usage
if __name__ == "__main__":
	csv_path = "quant-research-JPMC/t1/Nat_Gas.csv"
	df = pd.read_csv(csv_path)
	df['Dates'] = pd.to_datetime(df['Dates'])
	df = df.set_index('Dates')
	df = df.sort_index()

	print("--- SARIMA ---")
	sarima_model = sarima.fit_sarima(df.iloc[:int(len(df)*0.8)])
	backtest_model(sarima_model, lambda m, d: None, lambda m, s, e: sarima.predict(m, s, e), df, model_name="SARIMA")

	print("--- Linear Regression ---")
	linear_model = LinearTimeSeries()
	backtest_model(linear_model, lambda m, d: m.fit(d), lambda m, s, e: m.predict(s, e), df, model_name="Linear Regression")

	print("--- Polynomial Regression (deg=2) ---")
	poly_model = PolynomialTimeSeries(degree=2)
	backtest_model(poly_model, lambda m, d: m.fit(d), lambda m, s, e: m.predict(s, e), df, model_name="Polynomial Regression (deg=2)")
