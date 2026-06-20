import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

# تنظیمات اولیه
RESULTS_DIR = "results"
CSV_FILE = os.path.join("first_dataset.csv")

st.set_page_config(
    page_title="MQTT Performance Dashboard",
    page_icon="📊",
    layout="wide"
)

st.title("📡 MQTT Broker Performance Dashboard (EMQX Test Results)")
st.markdown("این داشبورد برای تحلیل داده‌های عملکردی EMQX طراحی شده است.")

# خواندن داده‌ها
@st.cache_data
def load_data():
    if not os.path.exists(CSV_FILE):
        st.error("❌ فایل emqx_dataset.csv یافت نشد. ابتدا generate_dataset.py را اجرا کنید.")
        st.stop()
    df = pd.read_csv(CSV_FILE)
    df = df[df["avg_latency"] > 0]
    return df

df = load_data()

# فیلترهای سمت چپ
st.sidebar.header("🔍 فیلترها")
qos_selected = st.sidebar.multiselect("QoS Level:", sorted(df["qos"].unique()), default=sorted(df["qos"].unique()))
rate_selected = st.sidebar.multiselect("Message Rate:", sorted(df["message_rate"].unique()), default=sorted(df["message_rate"].unique()))
payload_selected = st.sidebar.multiselect("Payload Size:", sorted(df["payload_size"].unique()), default=sorted(df["payload_size"].unique()))
pub_selected = st.sidebar.slider("Publishers Range", int(df["publishers"].min()), int(df["publishers"].max()), (int(df["publishers"].min()), int(df["publishers"].max())))
sub_selected = st.sidebar.slider("Subscribers Range", int(df["subscribers"].min()), int(df["subscribers"].max()), (int(df["subscribers"].min()), int(df["subscribers"].max())))

filtered_df = df[
    (df["qos"].isin(qos_selected)) &
    (df["message_rate"].isin(rate_selected)) &
    (df["payload_size"].isin(payload_selected)) &
    (df["publishers"].between(pub_selected[0], pub_selected[1])) &
    (df["subscribers"].between(sub_selected[0], sub_selected[1]))
]

st.sidebar.success(f"{len(filtered_df)} رکورد انتخاب شده است.")

# نمایش جدول داده‌ها
st.subheader("📋 داده‌های فیلترشده")
st.dataframe(filtered_df.head(1200))

# انتخاب نوع نمودار
chart_type = st.sidebar.radio(
    "📈 نوع نمودار:",
    ["Latency vs Message Rate", "Throughput vs Payload Size", "Latency by QoS", "Correlation Heatmap"]
)

# رسم نمودار
st.subheader("📊 نمودار تحلیلی")

plt.style.use("seaborn-v0_8-deep")

if chart_type == "Latency vs Message Rate":
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.scatterplot(data=filtered_df, x="message_rate", y="avg_latency", hue="qos", palette="viridis", s=70)
    ax.set_title("Average Latency vs Message Rate")
    ax.set_xlabel("Message Rate (msg/s)")
    ax.set_ylabel("Average Latency (s)")
    st.pyplot(fig)

elif chart_type == "Throughput vs Payload Size":
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.lineplot(data=filtered_df, x="payload_size", y="subscriber_throughput", hue="qos", marker="o")
    ax.set_title("Subscriber Throughput vs Payload Size")
    ax.set_xlabel("Payload Size (bytes)")
    ax.set_ylabel("Subscriber Throughput (msg/s)")
    st.pyplot(fig)

elif chart_type == "Latency by QoS":
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(data=filtered_df, x="qos", y="avg_latency", palette="coolwarm")
    ax.set_title("Latency Distribution by QoS")
    ax.set_xlabel("QoS Level")
    ax.set_ylabel("Average Latency (s)")
    st.pyplot(fig)

elif chart_type == "Correlation Heatmap":
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = filtered_df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="YlGnBu", square=True, ax=ax)
    ax.set_title("Correlation Heatmap of MQTT Metrics")
    st.pyplot(fig)

# آمار توصیفی
st.subheader("📈 آماره‌های توصیفی")
st.write(filtered_df[["avg_latency", "median_latency", "p95_latency",
                      "publisher_throughput", "subscriber_throughput"]].describe())

st.markdown("---")
st.caption("📘 Developed for EMQX performance analysis — powered by Streamlit & Seaborn")
