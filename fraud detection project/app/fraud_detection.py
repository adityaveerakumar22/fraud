# ==============================
# IMPORT LIBRARIES
# ==============================

import streamlit as st
import pandas as pd
import joblib

# ==============================
# LOAD MODEL
# ==============================

model = joblib.load(
    "model/fraud_detection_pipeline.pkl"
)

# ==============================
# APP TITLE
# ==============================

st.title("💳 AI Fraud Detection System")

st.markdown("""
This system predicts whether a banking
transaction is fraudulent or not.
""")

st.divider()

# ==============================
# USER INPUTS
# ==============================

step = st.number_input(
    "Transaction Step",
    min_value=1,
    value=1
)

transaction_type = st.selectbox(
    "Transaction Type",
    [
        "PAYMENT",
        "TRANSFER",
        "CASH_OUT",
        "DEPOSIT"
    ]
)

amount = st.number_input(
    "Amount",
    min_value=0.0,
    value=1000.0
)

oldbalanceOrg = st.number_input(
    "Old Balance Sender",
    min_value=0.0,
    value=1000.0
)

newbalanceOrig = st.number_input(
    "New Balance Sender",
    min_value=0.0,
    value=0.0
)

oldbalanceDest = st.number_input(
    "Old Balance Receiver",
    min_value=0.0,
    value=0.0
)

newbalanceDest = st.number_input(
    "New Balance Receiver",
    min_value=0.0,
    value=0.0
)

# ==============================
# FEATURE ENGINEERING
# ==============================

balanceDiffOrig = (
    oldbalanceOrg - newbalanceOrig
)

balanceDiffDest = (
    newbalanceDest - oldbalanceDest
)

isLargeTransaction = (
    1 if amount > 200000 else 0
)

isTransferOrCashout = (
    1 if transaction_type
    in ["TRANSFER","CASH_OUT"]
    else 0
)

# ==============================
# PREDICTION BUTTON
# ==============================

if st.button("Predict Fraud"):

    input_data = pd.DataFrame([{

        "step": step,

        "type": transaction_type,

        "amount": amount,

        "oldbalanceOrg": oldbalanceOrg,

        "newbalanceOrig": newbalanceOrig,

        "oldbalanceDest": oldbalanceDest,

        "newbalanceDest": newbalanceDest,

        "balanceDiffOrig": balanceDiffOrig,

        "balanceDiffDest": balanceDiffDest,

        "isLargeTransaction": isLargeTransaction,

        "isTransferOrCashout":
        isTransferOrCashout

    }])

    # ==========================
    # MODEL PREDICTION
    # ==========================

    prediction = model.predict(input_data)[0]

    probability = model.predict_proba(
        input_data
    )[0][1]

    # ==========================
    # OUTPUT
    # ==========================

    st.subheader(
        f"Fraud Probability : {probability:.2f}"
    )

    if prediction == 1:

        st.error(
            "⚠️ Fraudulent Transaction Detected"
        )

    else:

        st.success(
            "✅ Legitimate Transaction"
        )