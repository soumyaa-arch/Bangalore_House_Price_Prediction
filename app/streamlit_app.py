# app/streamlit_app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os

import hashlib

USER_DB = "users.csv"

# Create empty user file if missing
if not os.path.exists(USER_DB):
    pd.DataFrame(columns=["email", "password_hash"]).to_csv(USER_DB, index=False)

# Load users
users = pd.read_csv(USER_DB)

st.sidebar.header("👤 User Access")

mode = st.sidebar.radio("Select Mode", ["Login", "Register"])

if mode == "Register":
    reg_email = st.sidebar.text_input("New Email")
    reg_password = st.sidebar.text_input("New Password", type="password")
    if st.sidebar.button("Register"):
        if not reg_email or not reg_password:
            st.sidebar.warning("Please fill both fields.")
        elif reg_email in users["email"].values:
            st.sidebar.warning("Email already registered.")
        else:
            hashed_pw = hashlib.sha256(reg_password.encode()).hexdigest()
            new_user = pd.DataFrame([[reg_email, hashed_pw]], columns=["email", "password_hash"])
            new_user.to_csv(USER_DB, mode="a", header=False, index=False)
            st.sidebar.success("Registered successfully! You can now log in.")

elif mode == "Login":
    email = st.sidebar.text_input("Email")
    password = st.sidebar.text_input("Password", type="password")

    if st.sidebar.button("Login"):
        if not email or not password:
            st.sidebar.warning("Please enter both fields.")
        else:
            hashed_pw = hashlib.sha256(password.encode()).hexdigest()
            if ((users["email"] == email) & (users["password_hash"] == hashed_pw)).any():
                st.session_state["logged_in"] = True
                st.session_state["user_email"] = email
                st.sidebar.success(f"Welcome, {email}!")
            else:
                st.sidebar.error("Invalid credentials.")


# If not logged in, stop here
if "logged_in" not in st.session_state or not st.session_state["logged_in"]:
    st.warning("Please log in to use the dashboard.")
    st.stop()

# ------------------------------
# APP CONFIGURATION
# ------------------------------
st.set_page_config(layout="wide", page_title="🏠 House Price Dashboard")
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# ------------------------------
# HELPER FUNCTIONS
# ------------------------------
@st.cache_data
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

def missing_summary(df):
    miss = df.isnull().sum().sort_values(ascending=False)
    miss_pct = (miss / len(df) * 100).round(2)
    return pd.DataFrame({"missing_count": miss, "missing_pct": miss_pct})

def quick_text_report(df):
    n_rows, n_cols = df.shape
    types = df.dtypes.value_counts().to_dict()
    text = f"Rows: {n_rows}  |  Columns: {n_cols}\n\nColumn types:\n"
    for t, c in types.items():
        text += f"- {t}: {c}\n"
    return text

def detect_anomalies_iforest(df, numeric_cols, contamination=0.01):
    iso = IsolationForest(contamination=contamination, random_state=42)
    X = df[numeric_cols].fillna(0)
    preds = iso.fit_predict(X)
    df = df.copy()
    df["_anomaly_iforest"] = (preds == -1)
    return df

def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = float(np.sqrt(mse))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": float(mae), "MSE": float(mse), "RMSE": rmse, "R2": float(r2)}

# ------------------------------
# DASHBOARD UI
# ------------------------------
st.title("🏠 House Price Dashboard — Beginner Friendly")

st.sidebar.header("⚙️ Controls")
uploaded_file = st.sidebar.file_uploader("📂 Upload CSV", type=["csv"])
contamination = st.sidebar.slider("Anomaly contamination (IsolationForest)", 0.0, 0.2, 0.01, step=0.005)
run_model = st.sidebar.checkbox("Train model on uploaded data")
target_col = st.sidebar.text_input("Target column name (exact)", value="price")
show_profile = st.sidebar.checkbox("Show automatic EDA (profile)", value=False)

if uploaded_file is None:
    st.info("⬆️ Upload a CSV file from the sidebar to begin. Example: Bengaluru_House_Data.csv")
else:
    df = load_csv(uploaded_file)
    st.subheader("📊 Top 10 Rows")
    st.dataframe(df.head(10))

    st.subheader("📉 Missing Values (Column-wise)")
    miss = missing_summary(df)
    st.dataframe(miss)

    st.subheader("🟨 Table Preview (Nulls Highlighted)")
    def highlight_null(s):
        return ['background-color: yellow' if pd.isnull(v) else '' for v in s]
    st.dataframe(df.head(200).style.apply(highlight_null, axis=0))

    st.subheader("🧾 Quick Textual EDA Report")
    st.text(quick_text_report(df))

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    if numeric_cols:
        st.subheader("📈 Numeric Column Distributions")
        sel_col = st.selectbox("Pick numeric column", numeric_cols)
        fig = px.histogram(df, x=sel_col, nbins=50, title=f"Distribution of {sel_col}")
        st.plotly_chart(fig, use_container_width=True)

    # ---- Anomaly Detection ----
    if st.button("🔍 Detect Anomalies (IsolationForest)"):
        if not numeric_cols:
            st.warning("No numeric columns available for anomaly detection.")
        else:
            df = detect_anomalies_iforest(df, numeric_cols, contamination=contamination)
            n_anom = int(df["_anomaly_iforest"].sum())
            st.success(f"Detected {n_anom} anomalies. (column: _anomaly_iforest)")
            st.dataframe(df[df["_anomaly_iforest"]].head(50))

    # ---- Optional Auto Profile ----
    if show_profile:
        try:
            from ydata_profiling import ProfileReport
            profile = ProfileReport(df, minimal=True)
            html = profile.to_html()
            st.components.v1.html(html, height=800, scrolling=True)
        except Exception as ex:
            st.error("Error creating profile. Install ydata-profiling: " + str(ex))

    # ---- Model Training ----
    if run_model:
        if target_col not in df.columns:
            st.error(f"Target column '{target_col}' not found. Please type the exact column name (case-sensitive).")
        else:
            st.subheader("🤖 Model Training (Linear Regression & Random Forest)")
            df_model = df.dropna(subset=[target_col]).copy()
            X = df_model.select_dtypes(include=np.number).drop(columns=[target_col], errors="ignore").fillna(0)
            y = df_model[target_col].values

            if X.shape[1] == 0:
                st.error("No numeric features available for modeling.")
            else:
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                scaler = StandardScaler().fit(X_train)
                X_train_s = scaler.transform(X_train)
                X_test_s = scaler.transform(X_test)

                # Linear Regression
                lr = LinearRegression().fit(X_train_s, y_train)
                lr_pred = lr.predict(X_test_s)
                lr_metrics = compute_metrics(y_test, lr_pred)

                # Random Forest
                rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
                rf_pred = rf.predict(X_test)
                rf_metrics = compute_metrics(y_test, rf_pred)

                st.write("📉 **Linear Regression Metrics:**", lr_metrics)
                st.write("🌲 **Random Forest Metrics:**", rf_metrics)

                fig2 = px.scatter(x=y_test, y=rf_pred, labels={"x": "Actual", "y": "Predicted"}, title="Random Forest: Actual vs Predicted")
                st.plotly_chart(fig2, use_container_width=True)

                if st.button("💾 Save RandomForest Model & Scaler"):
                    joblib.dump(rf, "models/best_model_rf.pkl")
                    joblib.dump(scaler, "models/scaler.pkl")
                    st.success("✅ Saved: models/best_model_rf.pkl and models/scaler.pkl")
