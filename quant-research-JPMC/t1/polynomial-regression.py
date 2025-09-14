import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

class PolynomialTimeSeries:
	def __init__(self, degree=2):
		self.degree = degree
		self.poly = PolynomialFeatures(degree)
		self.model = LinearRegression()
		self.fitted = False

	def fit(self, df):
		X = np.arange(len(df)).reshape(-1, 1)
		X_poly = self.poly.fit_transform(X)
		y = df['Prices'].values
		self.model.fit(X_poly, y)
		self.start_date = df.index[0]
		self.train_len = len(df)
		self.fitted = True

	def predict(self, start_date, end_date):
		n_months = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month) + 1
		X_pred = np.arange(self.train_len, self.train_len + n_months).reshape(-1, 1)
		X_pred_poly = self.poly.transform(X_pred)
		forecast_index = pd.date_range(start_date, periods=n_months, freq='M')
		forecast_prices = self.model.predict(X_pred_poly)
		forecast_df = pd.DataFrame({'Prices': forecast_prices}, index=forecast_index)
		return forecast_df
