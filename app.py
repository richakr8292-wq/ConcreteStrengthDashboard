import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from xgboost import XGBRegressor

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Concrete Strength Dashboard",
    page_icon="🏗️",
    layout="wide"
)

# -------------------------------
# SESSION STATE
# -------------------------------
if "trained" not in st.session_state:
    st.session_state.trained = False

if "xgb_model" not in st.session_state:
    st.session_state.xgb_model = None

# -------------------------------
# UI
# -------------------------------
st.markdown("""
<style>
.main {
    background: linear-gradient(-45deg, #020617, #0f172a, #1e293b, #020617);
}
h1 {text-align:center; color:#38bdf8;}
</style>
""", unsafe_allow_html=True)

st.title("🏗️ Concrete Strength AI Dashboard")

# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_excel("./concrete.xlsx")
target_col = [col for col in df.columns if 'strength' in col.lower()][0]
df = df.select_dtypes(include=[np.number])
df = df.dropna(subset=[target_col])

X = df.drop(columns=[target_col])
y = df[target_col]

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.title("⚙️ Control Panel")

if st.sidebar.button("🚀 Train Models"):
    st.session_state.trained = True

train = st.session_state.trained

# -------------------------------
# FULL DATA ANALYSIS (FIXED)
# -------------------------------
with st.expander("📊 Full Data Analysis"):

    st.subheader("First 5 Rows")
    st.dataframe(df.head())

    st.subheader("Shape")
    st.write(df.shape)

    st.subheader("Describe")
    st.dataframe(df.describe())

    st.subheader("Mean")
    st.dataframe(df.mean())

    st.subheader("Median")
    st.dataframe(df.median())

    st.subheader("Mode")
    st.dataframe(df.mode().iloc[0])

    st.subheader("Standard Deviation")
    st.dataframe(df.std())

    st.subheader("Variance")
    st.dataframe(df.var())

    st.subheader("Min / Max / Range")
    st.dataframe(df.min())
    st.dataframe(df.max())
    st.dataframe(df.max() - df.min())

    st.subheader("Skewness")
    st.dataframe(df.skew())

    st.subheader("Kurtosis")
    st.dataframe(df.kurtosis())

    st.subheader("Correlation")
    st.dataframe(df.corr())

    st.subheader("Missing Values")
    st.dataframe(df.isnull().sum())

# -------------------------------
# TRAIN
# -------------------------------
if train:

    with st.spinner("🤖 Training models... please wait..."):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        results = []

        def evaluate(model, name):
            model.fit(X_train, y_train)
            preds = model.predict(X_test)

            mae = mean_absolute_error(y_test, preds)
            rmse = np.sqrt(mean_squared_error(y_test, preds))
            r2 = r2_score(y_test, preds)

            results.append([name, mae, rmse, r2])
            return preds, model

        pred_lr, _ = evaluate(Pipeline([("imputer", SimpleImputer()), ("model", LinearRegression())]), "Linear Regression")
        pred_rf, _ = evaluate(Pipeline([("imputer", SimpleImputer()), ("model", RandomForestRegressor())]), "Random Forest")
        pred_gb, _ = evaluate(Pipeline([("imputer", SimpleImputer()), ("model", GradientBoostingRegressor())]), "Gradient Boosting")
        pred_svr, _ = evaluate(Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", SVR())]), "SVR")

        pred_xgb, xgb_model = evaluate(
            Pipeline([
                ("imputer", SimpleImputer()),
                ("model", XGBRegressor(n_estimators=50, max_depth=3))
            ]),
            "XGBoost"
        )

        results_df = pd.DataFrame(results, columns=["Model","MAE","RMSE","R2"])

        # SAVE MODEL (FIXED)
        st.session_state.xgb_model = xgb_model
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test

    st.success("✅ Models trained successfully!")

    # -------------------------------
    # MODEL PERFORMANCE
    # -------------------------------
    st.header("📊 Model Performance")
    st.dataframe(results_df)

    st.plotly_chart(px.bar(results_df, x="Model", y="R2", color="Model"),
                    width="stretch", theme="streamlit")

    # -------------------------------
    # CROSS VALIDATION
    # -------------------------------
    st.header("🔁 Cross Validation")

    models = {
        "LR": Pipeline([("imputer", SimpleImputer()), ("model", LinearRegression())]),
        "RF": Pipeline([("imputer", SimpleImputer()), ("model", RandomForestRegressor())]),
        "GB": Pipeline([("imputer", SimpleImputer()), ("model", GradientBoostingRegressor())]),
        "SVR": Pipeline([("imputer", SimpleImputer()), ("scaler", StandardScaler()), ("model", SVR())]),
        "XGB": Pipeline([("imputer", SimpleImputer()), ("model", XGBRegressor(n_estimators=50, max_depth=3))])
    }

    cv_results = []

    for name, model in models.items():
        score = cross_val_score(model, X, y, cv=3, scoring="r2", n_jobs=1)
        cv_results.append([name, score.mean()])

    cv_df = pd.DataFrame(cv_results, columns=["Model","CV Score"])
    st.dataframe(cv_df)

    st.plotly_chart(px.bar(cv_df, x="Model", y="CV Score", color="Model"),
                    width="stretch", theme="streamlit")

    # -------------------------------
    # ERROR ANALYSIS
    # -------------------------------
    preds = st.session_state.xgb_model.predict(st.session_state.X_test)
    errors = st.session_state.y_test - preds

    st.header("📊 Error Analysis")

    st.plotly_chart(px.histogram(errors, nbins=30),
                    width="stretch", theme="streamlit")

    st.plotly_chart(px.scatter(x=preds, y=errors),
                    width="stretch", theme="streamlit")

    # -------------------------------
    # PREDICTION (FIXED)
    # -------------------------------
    st.header("🔮 Manual Prediction")

with st.form("prediction_form"):

    user_input = {}
    cols = st.columns(3)

    for i, col in enumerate(X.columns):
        user_input[col] = cols[i % 3].slider(
            col,
            float(X[col].min()),
            float(X[col].max()),
            float(X[col].mean())
        )

    submitted = st.form_submit_button("🚀 Predict")

if submitted:
    if st.session_state.xgb_model is not None:
        pred = st.session_state.xgb_model.predict(pd.DataFrame([user_input]))[0]

        # 🎯 PREMIUM RESULT UI
        st.markdown("## 🎯 Prediction Result")

        if pred < 20:
            st.error(f"⚠️ Low Strength: {pred:.2f}")
        elif pred < 40:
            st.warning(f"🟡 Medium Strength: {pred:.2f}")
        else:
            st.success(f"🟢 High Strength: {pred:.2f}")

    else:
        st.error("❌ Model not trained yet")

else:
    st.info("👈 Click Train Models")