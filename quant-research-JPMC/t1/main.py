import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sameria.py import sarima
from datetime import datetime, timedelta

# Load the data
def load_data(csv_path):
    df = pd.read_csv(csv_path)
    df['Dates'] = pd.to_datetime(df['Dates'])
    df = df.set_index('Dates')
    df = df.sort_index()
    return df

# Estimate price for a given date
def estimate_price(date_str, model, df):
    date = pd.to_datetime(date_str)
    last_date = df.index[-1]
    if date <= last_date:
        # If date is in the historical range, interpolate
        if date in df.index:
            return float(df.loc[date, 'Prices'])
        else:
            # Interpolate between known dates
            return float(np.interp(date.value, df.index.values, df['Prices'].values))
    else:
        # If date is in the future, forecast
        months_ahead = (date.year - last_date.year) * 12 + (date.month - last_date.month)
        if months_ahead <= 0:
            return float(np.interp(date.value, df.index.values, df['Prices'].values))
        forecast = model.get_forecast(steps=months_ahead)
        forecast_index = pd.date_range(last_date + pd.offsets.MonthEnd(1), periods=months_ahead, freq='M')
        forecast_prices = forecast.predicted_mean
        forecast_df = pd.DataFrame({'Prices': forecast_prices}, index=forecast_index)
        if date in forecast_df.index:
            return float(forecast_df.loc[date, 'Prices'])
        else:
            # Interpolate within forecast
            return float(np.interp(date.value, forecast_df.index.values, forecast_df['Prices'].values))

# Visualize data and forecast
def visualize(df, model, forecast_months=12):
    last_date = df.index[-1]
    forecast = model.get_forecast(steps=forecast_months)
    forecast_index = pd.date_range(last_date + pd.offsets.MonthEnd(1), periods=forecast_months, freq='M')
    forecast_prices = forecast.predicted_mean
    plt.figure(figsize=(12,6))
    plt.plot(df.index, df['Prices'], label='Historical Prices')
    plt.plot(forecast_index, forecast_prices, label='Forecast Prices', linestyle='--')
    plt.xlabel('Date')
    plt.ylabel('Natural Gas Price')
    plt.title('Natural Gas Price History and Forecast')
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    csv_path = "quant-research-JPMC/t1/Nat_Gas.csv"
    df = load_data(csv_path)
    model = sarima.fit_sarima(df)
    # Example usage
    test_date = "12/31/2025"
    price = estimate_price(test_date, model, df)
    print(f"Estimated price for {test_date}: {price:.2f}")
    visualize(df, model, forecast_months=12)
