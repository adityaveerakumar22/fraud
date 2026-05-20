# ==============================
# IMPORT LIBRARIES
# ==============================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from sklearn.ensemble import RandomForestClassifier

# ==============================
# LOAD DATASET
# ==============================

df = pd.read_csv("/fraud detection project/data/fraud_detection.csv")

print(df.head())

# ==============================
# DROP UNUSED COLUMNS
# ==============================

df_model = df.drop(
    ["nameOrig","nameDest","isFlaggedFraud"],
    axis=1
)

# ==============================
# FEATURE ENGINEERING
# ==============================

# Sender balance difference
df_model["balanceDiffOrig"] = (
    df_model["oldbalanceOrg"]
    - df_model["newbalanceOrig"]
)

# Receiver balance difference
df_model["balanceDiffDest"] = (
    df_model["newbalanceDest"]
    - df_model["oldbalanceDest"]
)

# Large transaction
df_model["isLargeTransaction"] = (
    df_model["amount"] > 200000
).astype(int)

# Fraud mostly happens in transfer/cashout
df_model["isTransferOrCashout"] = (
    df_model["type"].isin(["TRANSFER","CASH_OUT"])
).astype(int)

# ==============================
# FEATURES AND TARGET
# ==============================

y = df_model["isFraud"]

X = df_model.drop("isFraud",axis=1)

# ==============================
# CATEGORICAL + NUMERIC
# ==============================

categorical = ["type"]

numeric = [
    "step",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
    "balanceDiffOrig",
    "balanceDiffDest",
    "isLargeTransaction",
    "isTransferOrCashout"
]

# ==============================
# TRAIN TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    stratify=y,
    random_state=42
)

# ==============================
# PREPROCESSING
# ==============================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric),

        ("cat",
         OneHotEncoder(drop="first"),
         categorical)
    ]
)

# ==============================
# MODEL PIPELINE
# ==============================

pipeline = Pipeline([
    ("prep", preprocessor),

    ("clf", RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    ))
])

# ==============================
# TRAIN MODEL
# ==============================

pipeline.fit(X_train, y_train)

# ==============================
# PREDICTIONS
# ==============================

y_pred = pipeline.predict(X_test)

# ==============================
# EVALUATION
# ==============================

print("\nCLASSIFICATION REPORT\n")

print(classification_report(y_test, y_pred))

print("\nCONFUSION MATRIX\n")

print(confusion_matrix(y_test, y_pred))

accuracy = pipeline.score(X_test, y_test)

print("\nAccuracy :", accuracy * 100)

# ==============================
# SAVE MODEL
# ==============================

joblib.dump(
    pipeline,
    "model/fraud_detection_pipeline.pkl"
)

print("\nModel Saved Successfully")