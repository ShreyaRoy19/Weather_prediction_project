import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error


# =====================================
# 1. LOAD DATASET
# =====================================

data = pd.read_csv("weather_data.csv")

data["date"] = pd.to_datetime(data["date"])

data = data.sort_values("date")


# =====================================
# 2. CREATE DAY NUMBER
# =====================================

data["day_number"] = range(len(data))


# =====================================
# 3. CREATE FUTURE 7 DAYS
# =====================================

last_date = data["date"].max()

future_dates = pd.date_range(
    start=last_date + pd.Timedelta(days=1),
    periods=7
)

future_day_numbers = range(
    len(data),
    len(data) + 7
)


# =====================================
# 4. PREDICT WEATHER VALUES
# =====================================

features = ["temperature", "humidity", "rainfall", "wind_speed"]

predictions = {}


for feature in features:

    X = data[["day_number"]]
    y = data[feature]

    model = LinearRegression()

    model.fit(X, y)

    future_values = model.predict(
        pd.DataFrame({
            "day_number": future_day_numbers
        })
    )

    predictions[feature] = future_values


# =====================================
# 5. CREATE 7-DAY PREDICTION TABLE
# =====================================

prediction = pd.DataFrame({
    "Date": future_dates.strftime("%Y-%m-%d"),
    "Temperature": predictions["temperature"].round(2),
    "Humidity": predictions["humidity"].round(2),
    "Rainfall": predictions["rainfall"].round(2),
    "Wind Speed": predictions["wind_speed"].round(2)
})
# Save prediction results
prediction.to_csv("7_day_weather_prediction.csv", index=False)

print("\nPrediction saved successfully!")


# =====================================
# 6. DISPLAY RESULT
# =====================================

print("\nFUTURE 7 DAYS WEATHER PREDICTION")
print("=================================")

print(prediction.to_string(index=False))


# =====================================
# 7. TEMPERATURE GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    prediction["Date"],
    prediction["Temperature"],
    marker="o"
)

plt.title("7 Days Temperature Prediction")

plt.xlabel("Date")

plt.ylabel("Temperature (°C)")

plt.xticks(rotation=45)

plt.grid(True)

plt.tight_layout()

plt.show()


# =====================================
# 8. HUMIDITY GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    prediction["Date"],
    prediction["Humidity"],
    marker="o"
)

plt.title("7 Days Humidity Prediction")

plt.xlabel("Date")

plt.ylabel("Humidity (%)")

plt.xticks(rotation=45)

plt.grid(True)

plt.tight_layout()

plt.show()


# =====================================
# 9. RAINFALL GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.bar(
    prediction["Date"],
    prediction["Rainfall"]
)

plt.title("7 Days Rainfall Prediction")

plt.xlabel("Date")

plt.ylabel("Rainfall")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# =====================================
# 10. WIND SPEED GRAPH
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    prediction["Date"],
    prediction["Wind Speed"],
    marker="o"
)

plt.title("7 Days Wind Speed Prediction")

plt.xlabel("Date")

plt.ylabel("Wind Speed")

plt.xticks(rotation=45)

plt.grid(True)

plt.tight_layout()

plt.show()