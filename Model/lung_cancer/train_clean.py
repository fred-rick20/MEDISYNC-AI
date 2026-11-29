import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
import joblib
import json
import os

# Define the feature columns (order matters!)
FEATURE_COLUMNS = [
    'GENDER', 'AGE', 'SMOKING', 'YELLOW_FINGERS', 'ANXIETY', 'PEER_PRESSURE',
    'CHRONIC_DISEASE', 'FATIGUE', 'ALLERGY', 'WHEEZING', 'ALCOHOL_CONSUMING',
    'COUGHING', 'SHORTNESS_OF_BREATH', 'SWALLOWING_DIFFICULTY', 'CHEST_PAIN'
]

# Load data
DATA_PATH = os.path.join(os.path.dirname(__file__), 'surveylungcancer.csv')
df = pd.read_csv(DATA_PATH)

# Clean column names (remove spaces)
df.columns = [c.strip().replace(' ', '_').upper() for c in df.columns]

# Encode categorical variables
le_gender = LabelEncoder()
df['GENDER'] = le_gender.fit_transform(df['GENDER'])  # M=1, F=0 (or vice versa)
le_target = LabelEncoder()
df['LUNG_CANCER'] = le_target.fit_transform(df['LUNG_CANCER'])  # YES=1, NO=0

# Convert 2/1 to 1/0 for symptoms (all except GENDER, AGE)
for col in FEATURE_COLUMNS[2:]:
    df[col] = df[col].apply(lambda x: 1 if x == 2 else 0)

# Handle missing values
imputer = SimpleImputer(strategy='most_frequent')
df[FEATURE_COLUMNS] = imputer.fit_transform(df[FEATURE_COLUMNS])

# Scale features
scaler = StandardScaler()
df[FEATURE_COLUMNS] = scaler.fit_transform(df[FEATURE_COLUMNS])

# Split features and target
y = df['LUNG_CANCER']
X = df[FEATURE_COLUMNS]

# Train/test split (optional, for validation)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Train model
model = LogisticRegression(max_iter=200, solver='lbfgs')
model.fit(X_train, y_train)

# Save model, scaler, imputer, and feature list
joblib.dump(model, os.path.join(os.path.dirname(__file__), 'logistic_model_clean.pkl'))
joblib.dump(scaler, os.path.join(os.path.dirname(__file__), 'scaler_clean.pkl'))
joblib.dump(imputer, os.path.join(os.path.dirname(__file__), 'imputer_clean.pkl'))
with open(os.path.join(os.path.dirname(__file__), 'feature_list_clean.json'), 'w') as f:
    json.dump(FEATURE_COLUMNS, f)

print('Training complete. Model, scaler, imputer, and feature list saved.') 