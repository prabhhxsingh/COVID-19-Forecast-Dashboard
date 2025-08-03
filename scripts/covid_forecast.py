import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Step 1: Load data
df = pd.read_csv('./data/time_series_raw.csv')

# Step 2: Filter for India and drop unnecessary columns
india_df = df[df['Country/Region'] == 'India']
india_df = india_df.drop(columns=['Province/State', 'Lat', 'Long', 'Country/Region'])

# Step 3: Transpose the data
india_df = india_df.T
india_df.reset_index(inplace=True)
india_df.columns = ['date', 'total_cases']
india_df['date'] = pd.to_datetime(india_df['date'])

# Step 4: Calculate daily new cases
india_df['new_cases'] = india_df['total_cases'].diff().fillna(0)
india_df['new_cases'] = india_df['new_cases'].apply(lambda x: max(x, 0))  # remove negative

# Step 5: Prepare for Prophet
prophet_df = india_df[['date', 'new_cases']].rename(columns={'date': 'ds', 'new_cases': 'y'})

# Step 6: Train Prophet model
model = Prophet()
model.fit(prophet_df)

# Step 7: Create future dataframe
future = model.make_future_dataframe(periods=30)
forecast = model.predict(future)

# Step 8: Save results
india_df.to_csv('./data/india_covid_data.csv', index=False)
forecast.to_csv('./data/india_covid_forecast.csv', index=False)

# Step 9: Plot forecast
fig = model.plot(forecast)
plt.title('COVID-19 Daily New Cases Forecast for India')
plt.xlabel('Date')
plt.ylabel('New Cases')
plt.tight_layout()
plt.savefig('./data/covid_forecast_plot.png')
plt.show()

# Additional Plot 1: Daily New Cases Over Time
plt.figure(figsize=(10, 4))
plt.plot(india_df['date'], india_df['new_cases'], label='Daily New Cases')
plt.title('Daily New COVID-19 Cases in India')
plt.xlabel('Date')
plt.ylabel('New Cases')
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.savefig('./data/daily_new_cases.png')
plt.close()

# Additional Plot 2: 7-Day Moving Average
india_df['7_day_avg'] = india_df['new_cases'].rolling(window=7).mean()
plt.figure(figsize=(10, 4))
plt.plot(india_df['date'], india_df['new_cases'], alpha=0.5, label='Daily Cases')
plt.plot(india_df['date'], india_df['7_day_avg'], color='red', label='7-Day Avg')
plt.title('Daily New Cases with 7-Day Moving Average')
plt.xlabel('Date')
plt.ylabel('Cases')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('./data/moving_avg_cases.png')
plt.close()

# Additional Plot 3: Forecast Components (Trend & Seasonality)
fig2 = model.plot_components(forecast)
fig2.savefig('./data/forecast_components.png')

# Additional Plot 4: Zoomed Forecast (last 60 + future)
plt.figure(figsize=(10, 4))
cutoff_date = forecast['ds'].max() - pd.Timedelta(days=90)
subset = forecast[forecast['ds'] >= cutoff_date]
plt.plot(subset['ds'], subset['yhat'], label='Predicted')
plt.fill_between(subset['ds'], subset['yhat_lower'], subset['yhat_upper'], alpha=0.3)
plt.title('Zoomed Forecast: Last 60 Days + 30 Future')
plt.xlabel('Date')
plt.ylabel('Cases')
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.savefig('./data/zoomed_forecast.png')
plt.close()
