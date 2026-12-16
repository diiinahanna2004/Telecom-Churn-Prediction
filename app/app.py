
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Telecom Churn Prediction",
    page_icon="📱",
    layout="wide"
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_DIR / "models" / "final_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "final_model_metadata.json"


# --------------------------------------------------
# Load model and metadata
# --------------------------------------------------

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


st.title("Telecom Customer Churn Prediction")
st.write(
    "Enter customer information to estimate whether the customer "
    "is at risk of leaving the telecom service."
)

if not MODEL_PATH.exists():
    st.error(f"Final model not found: {MODEL_PATH}")
    st.stop()

if not METADATA_PATH.exists():
    st.error(f"Model metadata not found: {METADATA_PATH}")
    st.stop()

try:
    model = load_model()
    metadata = load_metadata()
except Exception as error:
    st.error(f"Could not load the final model: {error}")
    st.stop()


# --------------------------------------------------
# Validate final model metadata
# --------------------------------------------------

if metadata.get("model_status") != "final":
    st.error("The loaded model is not marked as the final model.")
    st.stop()

if metadata.get("model_name") != "KNN":
    st.error("Unexpected model. This application expects the final KNN model.")
    st.stop()

FEATURES = [
    "call_failure",
    "complains",
    "subscription_length",
    "charge_amount",
    "seconds_of_use",
    "frequency_of_use",
    "frequency_of_sms",
    "distinct_called_numbers",
    "age_group",
    "tariff_plan",
]

if metadata.get("features") != FEATURES:
    st.error("The model feature list does not match the application inputs.")
    st.stop()

THRESHOLD = float(metadata["threshold"])
POSITIVE_CLASS = metadata["positive_class"]
SCORE_METHOD = metadata["score_method"]

if not np.isfinite(THRESHOLD):
    st.error("The model threshold is invalid.")
    st.stop()

if not hasattr(model, "classes_") or POSITIVE_CLASS not in model.classes_:
    st.error("The positive class is not supported by the loaded model.")
    st.stop()


# --------------------------------------------------
# Sidebar: model information
# --------------------------------------------------

st.sidebar.header("Model Information")

st.sidebar.write("**Selected model:** K-Nearest Neighbors (KNN)")
st.sidebar.write("**Model status:** Final")
st.sidebar.write("**Preprocessing:** Scaled")
st.sidebar.write(
    f"**Training samples:** {metadata['training_samples']:,}"
)
st.sidebar.write(
    f"**Decision threshold:** {THRESHOLD:.6f}"
)
st.sidebar.write(
    f"**Number of neighbors:** "
    f"{metadata['model_parameters']['n_neighbors']}"
)
st.sidebar.write(
    f"**Distance metric:** "
    f"{metadata['model_parameters']['metric']}"
)

st.sidebar.caption(
    "The decision threshold was optimized using training cross-validation "
    "predictions. The final holdout was not used for threshold selection."
)


# --------------------------------------------------
# Customer input form
# --------------------------------------------------

st.header("Customer Information")

st.caption(
    "Enter the customer's actual feature values. The initial values are "
    "examples and should be replaced with real customer information."
)

with st.form("customer_input_form"):

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Usage Information")

        call_failure = st.number_input(
            "Call Failures",
            min_value=0,
            max_value=36,
            value=6
        )

        subscription_length = st.number_input(
            "Subscription Length",
            min_value=3,
            max_value=47,
            value=35
        )

        seconds_of_use = st.number_input(
            "Seconds of Use",
            min_value=0,
            max_value=16980,
            value=3058
        )

        frequency_of_use = st.number_input(
            "Frequency of Use",
            min_value=0,
            max_value=254,
            value=55
        )

        frequency_of_sms = st.number_input(
            "Frequency of SMS",
            min_value=0,
            max_value=522,
            value=22
        )

    with col2:
        st.subheader("Customer Information")

        complains = st.selectbox(
            "Has Complaints?",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        charge_amount = st.number_input(
            "Charge Amount",
            min_value=0,
            max_value=10,
            value=5
        )

        distinct_called_numbers = st.number_input(
            "Distinct Called Numbers",
            min_value=0,
            max_value=97,
            value=22
        )

        age_group = st.selectbox(
            "Age Group",
            options=[1, 2, 3, 4, 5],
            index=2
        )

        tariff_plan = st.selectbox(
            "Tariff Plan",
            options=[1, 2],
            format_func=lambda x: f"Plan {x}"
        )

    submitted = st.form_submit_button(
        "Predict Customer Churn",
        use_container_width=True
    )


# --------------------------------------------------
# Prediction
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
        "tariff_plan": tariff_plan,
    }

    input_df = pd.DataFrame([customer_data], columns=FEATURES)

    try:
        if SCORE_METHOD == "predict_proba":

            scores = model.predict_proba(input_df)

            if scores.ndim != 2 or scores.shape[0] != 1:
                raise ValueError("Unexpected prediction score shape.")

            positive_index = list(model.classes_).index(POSITIVE_CLASS)
            churn_score = float(scores[0, positive_index])

        elif SCORE_METHOD == "decision_function":

            raw_score = model.decision_function(input_df)

            if np.ndim(raw_score) != 1 or len(raw_score) != 1:
                raise ValueError(
                    "Unexpected decision function output shape."
                )

            if list(model.classes_).index(POSITIVE_CLASS) == 0:
                churn_score = -float(raw_score[0])
            else:
                churn_score = float(raw_score[0])

        else:
            raise ValueError(
                f"Unsupported score method: {SCORE_METHOD}"
            )

        if not np.isfinite(churn_score):
            raise ValueError("The model returned an invalid score.")

        if SCORE_METHOD == "predict_proba" and not 0 <= churn_score <= 1:
            raise ValueError("The model returned an invalid score range.")

        prediction = (
            POSITIVE_CLASS
            if churn_score >= THRESHOLD
            else next(
                cls for cls in model.classes_
                if cls != POSITIVE_CLASS
            )
        )

        is_churn = prediction == POSITIVE_CLASS

        st.divider()
        st.header("Prediction Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.metric(
                "Model Score",
                f"{churn_score:.4f}"
            )

        with result_col2:
            st.metric(
                "Decision Threshold",
                f"{THRESHOLD:.4f}"
            )

        st.progress(
            min(max(churn_score, 0.0), 1.0)
        )

        if is_churn:
            st.error(
                "Prediction: Customer is likely to churn."
            )
            st.write(
                "The customer's model score meets or exceeds "
                "the decision threshold."
            )
        else:
            st.success(
                "Prediction: Customer is unlikely to churn."
            )
            st.write(
                "The customer's model score is below "
                "the decision threshold."
            )

        st.caption(
            "Important: This KNN model score is not a calibrated "
            "probability of churn. It is used with the optimized "
            "decision threshold to classify the customer."
        )

        st.caption(
            "This prediction is generated by the final trained model. "
            "The model was not retrained or modified by this application."
        )

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Telecom Customer Churn Prediction | Machine Learning Project"
)
