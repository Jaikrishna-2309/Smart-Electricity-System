import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest

st.set_page_config(page_title="Smart Electricity System", layout="wide")

st.title("⚡ Smart Electricity System")

uploaded_file = st.file_uploader("Upload your dataset", type=["csv", "txt"])

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file, sep=";", low_memory=False)
    except Exception:
        df = pd.read_csv(uploaded_file)

    st.subheader("Dataset Preview")
    st.write(df.head())

    if "Date" in df.columns and "Time" in df.columns and "Global_active_power" in df.columns:
        df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], errors="coerce")
        df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")

        df = df[["datetime", "Global_active_power"]].dropna()
        df = df.set_index("datetime").resample("h").mean()

        st.subheader("📊 Electricity Usage")
        st.line_chart(df["Global_active_power"])

        st.subheader("⚠️ Anomaly Detection")
        iso = IsolationForest(contamination=0.01, random_state=42)
        df["anomaly"] = iso.fit_predict(df[["Global_active_power"]])

        anomalies = df[df["anomaly"] == -1]
        sample_df = df.iloc[:5000]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(sample_df.index, sample_df["Global_active_power"], label="Usage")
        ax.scatter(
            sample_df[sample_df["anomaly"] == -1].index,
            sample_df[sample_df["anomaly"] == -1]["Global_active_power"],
            color="red",
            label="Anomalies"
        )
        ax.set_title("Anomaly Detection")
        ax.legend()
        st.pyplot(fig)

        st.subheader("💰 Cost Estimation")
        tariff = st.number_input("Enter tariff ₹/kWh", value=5.0, min_value=0.0)
        df["cost"] = df["Global_active_power"] * tariff

        avg_cost = df["cost"].resample("D").sum().mean()
        st.metric("Average Daily Cost", f"₹ {avg_cost:.2f}")

        st.subheader("💡 Insights")
        hourly_avg = df.groupby(df.index.hour)["Global_active_power"].mean()
        peak = hourly_avg.idxmax()
        low = hourly_avg.idxmin()

        st.success(f"🔺 Peak usage hour: {peak}:00")
        st.info(f"🔻 Best time to use appliances: {low}:00")

        savings = (df["Global_active_power"].max() - df["Global_active_power"].min()) * tariff * 30
        st.warning(f"💡 Estimated possible monthly savings by shifting usage: ₹ {savings:.2f}")

    else:
        st.error("Dataset format not supported. Please upload a file with Date, Time, and Global_active_power columns.")