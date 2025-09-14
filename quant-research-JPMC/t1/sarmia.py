
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

class sarima:
    @staticmethod
    def fit_sarima(df):
        # SARIMA order can be tuned; here is a reasonable default for monthly data
        model = SARIMAX(df['Prices'], order=(1,1,1), seasonal_order=(1,1,1,12), enforce_stationarity=False, enforce_invertibility=False)
        results = model.fit(disp=False)
        return results

    @staticmethod
    def predict(model, start_date, end_date):
        # Predict prices from start_date to end_date (inclusive)
        months_ahead = (end_date.year - start_date.year) * 12 + (end_date.month - start_date.month) + 1
        forecast = model.get_forecast(steps=months_ahead)
        forecast_index = pd.date_range(start_date, periods=months_ahead, freq='M')
        forecast_prices = forecast.predicted_mean
        forecast_df = pd.DataFrame({'Prices': forecast_prices}, index=forecast_index)
        return forecast_df