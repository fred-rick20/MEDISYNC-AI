import joblib
import json
import os
import numpy as np
import pandas as pd
import sys

# Load feature list, model, scaler, and imputer
CURRENT_DIR = os.path.dirname(__file__)
with open(os.path.join(CURRENT_DIR, 'feature_list_clean.json')) as f:
    FEATURE_COLUMNS = json.load(f)

model = joblib.load(os.path.join(CURRENT_DIR, 'logistic_model_clean.pkl'))
scaler = joblib.load(os.path.join(CURRENT_DIR, 'scaler_clean.pkl'))
imputer = joblib.load(os.path.join(CURRENT_DIR, 'imputer_clean.pkl'))

def preprocess_input(features):
    df = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    print("Raw input DataFrame:\n", df, file=sys.stdout, flush=True)
    df[FEATURE_COLUMNS] = imputer.transform(df[FEATURE_COLUMNS])
    print("After imputation:\n", df, file=sys.stdout, flush=True)
    print("Columns before scaling:", df[FEATURE_COLUMNS].columns, file=sys.stdout, flush=True)
    print("Shape before scaling:", df[FEATURE_COLUMNS].shape, file=sys.stdout, flush=True)
    scaled = scaler.transform(df[FEATURE_COLUMNS].values)
    print("Scaled shape:", scaled.shape, file=sys.stdout, flush=True)
    return scaled

def predict_lung_cancer(features):
    """
    features: list of 15 values in the correct order
    Returns: prediction (0=Low Risk, 1=High Risk), probability (float)
    """
    scaled = preprocess_input(features)
    pred = model.predict(scaled)[0]
    prob = model.predict_proba(scaled)[0][1]
    print("Model prediction:", pred, file=sys.stdout, flush=True)
    print("Model probability:", prob, file=sys.stdout, flush=True)
    return int(pred), float(prob) 