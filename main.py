# main.py
import streamlit as   st
import pandas    as   pd
from   utils   import load_data_from_url, load_data_from_file

st.title("📈 Linear Regression App")

# Choose data source
source = st.radio("Choose data source:", ["Upload CSV", "Enter URL"])

df = None
if source == "Upload CSV":
    uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded_file:
        df = load_data_from_file(uploaded_file)
elif source == "Enter URL":
    url = st.text_input("Enter the URL to your CSV file")
    if url:
        try:
            df = load_data_from_url(url)
        except Exception as e:
            st.error(str(e))

# Show preview
if df is not None:
    st.subheader("📄 Data Preview")
    st.write(df.head())

from model import train_model

if df is not None:
    st.subheader("⚙️ Select Columns for Regression")
    feature_col = st.selectbox("Feature column (X)", df.columns)
    target_col = st.selectbox("Target column (y)", df.columns)

    if st.button("Train Linear Regression Model"):
        model = train_model(df, feature_col, target_col)
        st.success("✅ Model trained and saved as 'model.pkl'")

from model import load_model, predict
import matplotlib.pyplot as plt

if df is not None and "model.pkl" in st.session_state:
    model = load_model()
    X = df[[feature_col]]
    y = df[target_col]
    y_pred = predict(model, X)

    st.subheader("📊 Regression Plot")
    fig, ax = plt.subplots()
    ax.scatter(X, y, label="Actual", alpha=0.7)
    ax.plot(X, y_pred, color="red", label="Regression Line")
    ax.set_xlabel(feature_col)
    ax.set_ylabel(target_col)
    ax.legend()
    st.pyplot(fig)

