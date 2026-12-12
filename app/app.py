
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
from pathlib import Path

# --------------------------------------------------
# Page Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📱",
    layout="wide"
)

# --------------------------------------------------
# Model Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_DIR / "models"

MODEL_PATH = MODELS_DIR / "demo_model.joblib"
METADATA_PATH = MODELS_DIR / "demo_model_metadata.json"

# --------------------------------------------------
# Load Model and Metadata
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r") as f:
        return json.load(f)


try:
    model = load_model()
    metadata = load_metadata()

except Exception as e:
    st.error(f"Unable to load model artifacts: {e}")
    st.stop()

# --------------------------------------------------
# Application Header
# --------------------------------------------------

st.title("📱 Telecom Churn Prediction")

st.markdown(
    "Enter customer information to predict "
    "customer churn using machine learning."
)

if metadata["model_status"] == "demonstration":
    st.warning(
        "Demonstration model only. "
        "Final model selection is not yet completed."
    )

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("Model Information")

    st.write("Model:", metadata["model_name"])
    st.write("Status:", metadata["model_status"])
    st.write("Preprocessing:", metadata["preprocessing"])
    st.write("Training samples:", metadata["training_samples"])
    st.write("Decision threshold:", metadata["threshold"])

    st.divider()

    st.info(
        "The application uses the same preprocessing "
        "pipeline as the trained classifier."
    )

# --------------------------------------------------
# Customer Input Form
# --------------------------------------------------

st.header("Customer Information")

with st.form("customer_input_form"):

    col1, col2 = st.columns(2)

    with col1:

        call_failure = st.number_input(
            "Call Failure",
            min_value=0,
            max_value=36,
            value=6,
            step=1
        )

        complains = st.selectbox(
            "Complains",
            options=[0, 1],
            format_func=lambda x: "No" if x == 0 else "Yes"
        )

        subscription_length = st.number_input(
            "Subscription Length",
            min_value=3,
            max_value=47,
            value=35,
            step=1
        )

        charge_amount = st.selectbox(
            "Charge Amount Category",
            options=list(range(11))
        )

        seconds_of_use = st.number_input(
            "Seconds of Use",
            min_value=0,
            max_value=16980,
            value=3058,
            step=1
        )

    with col2:

        frequency_of_use = st.number_input(
            "Frequency of Use",
            min_value=0,
            max_value=254,
            value=55,
            step=1
        )

        frequency_of_sms = st.number_input(
            "Frequency of SMS",
            min_value=0,
            max_value=522,
            value=22,
            step=1
        )

        distinct_called_numbers = st.number_input(
            "Distinct Called Numbers",
            min_value=0,
            max_value=97,
            value=22,
            step=1
        )

        age_group = st.selectbox(
            "Age Group",
            options=[1, 2, 3, 4, 5],
            index=2
        )

        tariff_plan = st.selectbox(
            "Tariff Plan",
            options=[1, 2]
        )

    submitted = st.form_submit_button(
        "Predict Churn",
        width="stretch"
    )

# --------------------------------------------------
# Prepare Customer Data
# --------------------------------------------------

if submitted:

    customer_data = {
        "call_failure": call_failure,
        "complains": complains,
        "subscription_length": subscription_length,
        "charge_amount": charge_amount,
        "seconds_of_use": seconds_of_use,
        "frequency_of_use": frequency_of_use,
        "frequency_of_sms": frequency_of_sms,
        "distinct_called_numbers": distinct_called_numbers,
        "age_group": age_group,
        "tariff_plan": tariff_plan
    }

    customer_df = pd.DataFrame([customer_data])

    customer_df = customer_df[metadata["features"]]

    st.subheader("Customer Input Summary")

    st.dataframe(
        customer_df,
        width="stretch",
        hide_index=True
    )

    # Generate churn score and classification
    try:

        threshold = float(metadata["threshold"])
        positive_class = metadata["positive_class"]
        score_method = metadata["score_method"]

        classes = list(model.classes_)

        if positive_class not in classes:
            raise ValueError("Positive class not found.")

        if score_method == "predict_proba":

            positive_index = classes.index(positive_class)

            churn_score = float(
                model.predict_proba(customer_df)[0, positive_index]
            )

        elif score_method == "decision_function":

            if len(classes) != 2:
                raise ValueError("Binary classifier required.")

            churn_score = float(
                model.decision_function(customer_df)[0]
            )

            if positive_class != classes[1]:
                churn_score = -churn_score

        else:
            raise ValueError("Unsupported scoring method.")

        if not np.isfinite(churn_score):
            raise ValueError("Invalid model score.")

        if not np.isfinite(threshold):
            raise ValueError("Invalid decision threshold.")

        prediction = int(churn_score >= threshold)

        st.divider()
        st.subheader("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Churn Model Score",
                f"{churn_score:.4f}"
            )

        with result_col2:
            st.metric(
                "Decision Threshold",
                f"{threshold:.4f}"
            )

        if prediction == 1:

            st.error(
                "Prediction: CHURN"
            )

            st.write(
                "The model classifies this customer "
                "as likely to leave the telecom company."
            )

        else:

            st.success(
                "Prediction: NO CHURN"
            )

            st.write(
                "The model classifies this customer "
                "as likely to remain with the company."
            )

        if not metadata.get("probability_calibrated", False):

            st.caption(
                "The displayed model score is not a "
                "calibrated probability of customer churn."
            )

        if not metadata.get("threshold_optimized", False):

            st.caption(
                "The current decision threshold is "
                "temporary and has not been optimized."
            )

    except Exception as e:

        st.error(f"Prediction failed: {e}")

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Telecom Churn Prediction | Machine Learning Project"
)
