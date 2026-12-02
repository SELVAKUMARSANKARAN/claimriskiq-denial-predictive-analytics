
import streamlit as st
import requests
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
API = "https://remx-backend.onrender.com"

st.set_page_config(
    page_title="REMX Predictive Analytics",
    layout="wide"
)

st.title("REMX")
st.subheader("Healthcare Claims Denial Predictive Analytics")
st.caption("Version 1.0 | Synthetic data | Local ML PoC")

try:
    response = requests.get(API + "/model-info", timeout=10)
    response.raise_for_status()
    metadata = response.json()
except requests.RequestException:
    st.error("Backend unavailable. Start FastAPI first.")
    st.stop()

st.sidebar.success("Backend Connected")
st.sidebar.write("Model:", metadata["model"])
st.sidebar.write("Version:", metadata["version"])

page = st.sidebar.radio(
    "Navigation",
    [
        "Model Dashboard",
        "Individual Prediction",
        "Bulk Prediction"
    ]
)

if page == "Model Dashboard":

    st.header("Model Performance")

    metrics = metadata["test_metrics"]

    cols = st.columns(5)

    for col, key in zip(
        cols,
        ["accuracy", "precision", "recall",
         "f1_score", "roc_auc"]
    ):
        col.metric(
            key.replace("_", " ").upper(),
            f"{metrics[key] * 100:.2f}%"
        )

    st.subheader("Algorithm Comparison")

    comparison = pd.read_csv(
        BASE_DIR / "reports" / "model_comparison.csv"
    )

    st.dataframe(comparison, use_container_width=True)

    st.bar_chart(
        comparison.set_index("Model")[
            ["Precision", "Recall", "F1 Score", "ROC-AUC"]
        ]
    )

elif page == "Individual Prediction":

    st.header("Claim Denial Prediction")

    amount = st.number_input(
        "Claim Amount ($)",
        min_value=0.0,
        value=1500.0
    )

    auth = st.selectbox(
        "Missing Authorization?", ["No", "Yes"]
    )

    eligibility = st.selectbox(
        "Eligibility Verified?", ["Yes", "No"]
    )

    coding = st.selectbox(
        "Coding Error?", ["No", "Yes"]
    )

    if st.button("Predict Denial Risk"):

        payload = {
            "claim_amount": amount,
            "missing_auth": int(auth == "Yes"),
            "eligibility_verified": int(eligibility == "Yes"),
            "coding_error": int(coding == "Yes")
        }

        try:
            response = requests.post(
                API + "/predict",
                json=payload,
                timeout=30
            )

            response.raise_for_status()
            result = response.json()

            st.metric(
                "Estimated Denial Probability",
                f"{result['denial_probability'] * 100:.2f}%"
            )

            if result["prediction"] == "Denial Risk":
                st.error("Claim flagged for manual review")
            else:
                st.success("Claim not flagged by model")

            st.write("Model:", result["model"])
            st.caption("Prediction is advisory, not a claim decision.")

        except requests.RequestException as e:
            st.error(str(e))

elif page == "Bulk Prediction":

    st.header("Bulk Claims Prediction")

    features = metadata["features"]

    st.write("Required CSV columns:", features)

    uploaded = st.file_uploader(
        "Upload Synthetic Claims CSV",
        type=["csv"]
    )

    if uploaded is not None:

        try:
            df = pd.read_csv(uploaded)
        except Exception as e:
            st.error(str(e))
            st.stop()

        st.dataframe(df.head())

        if not all(c in df.columns for c in features):
            st.error("Required columns are missing.")
            st.stop()

        if st.button("Run Bulk Prediction"):

            try:
                inputs = df[features].apply(
                    pd.to_numeric, errors="raise"
                )

                if inputs.isna().any().any():
                    raise ValueError("Missing input values.")

                if not inputs[features[1:]].isin([0, 1]).all().all():
                    raise ValueError("Binary fields must be 0 or 1.")

                if not inputs["claim_amount"].ge(0).all():
                    raise ValueError("Claim amount must be non-negative.")

                records = inputs.to_dict(orient="records")

                response = requests.post(
                    API + "/predict-batch",
                    json=records,
                    timeout=120
                )

                response.raise_for_status()

                predictions = pd.DataFrame(response.json())

                output = pd.concat(
                    [df.reset_index(drop=True), predictions],
                    axis=1
                )

                st.success("Bulk prediction completed.")

                st.dataframe(output)

                st.download_button(
                    "Download Prediction Results",
                    output.to_csv(index=False),
                    "remx_predictions.csv",
                    "text/csv"
                )

            except Exception as e:
                st.error(str(e))
