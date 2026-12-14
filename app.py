import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Weather Prediction",
    page_icon="🌤️",
    layout="wide"
)

st.title("🌤️ 7 Days Weather Prediction")
st.write("Machine Learning Based Weather Prediction System")

# Load prediction data
data = pd.read_csv("7_day_weather_prediction.csv")

# Display prediction table
st.subheader("📅 Future 7 Days Weather Prediction")

st.dataframe(
    data,
    use_container_width=True
)

# Temperature chart
st.subheader("🌡️ Temperature Prediction")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    data["Date"],
    data["Temperature"],
    marker="o"
)

ax.set_xlabel("Date")
ax.set_ylabel("Temperature (°C)")
ax.set_title("7 Days Temperature Prediction")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

# Humidity chart
st.subheader("💧 Humidity Prediction")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    data["Date"],
    data["Humidity"],
    marker="o"
)

ax.set_xlabel("Date")
ax.set_ylabel("Humidity (%)")
ax.set_title("7 Days Humidity Prediction")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

# Rainfall chart
st.subheader("🌧️ Rainfall Prediction")

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    data["Date"],
    data["Rainfall"]
)

ax.set_xlabel("Date")
ax.set_ylabel("Rainfall")
ax.set_title("7 Days Rainfall Prediction")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

# Wind speed chart
st.subheader("💨 Wind Speed Prediction")

fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(
    data["Date"],
    data["Wind Speed"],
    marker="o"
)

ax.set_xlabel("Date")
ax.set_ylabel("Wind Speed")
ax.set_title("7 Days Wind Speed Prediction")

plt.xticks(rotation=45)
plt.tight_layout()

st.pyplot(fig)

st.success("✅ 7 Days Weather Prediction Completed!")