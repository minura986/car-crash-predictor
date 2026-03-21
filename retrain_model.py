"""
retrain_model.py
Retrains the car crash severity prediction model with a balanced,
realistic synthetic dataset so all 3 classes (Fatal, Minor Injury,
Severe Injury) are predicted correctly.
"""

import numpy as np
import pandas as pd
import joblib
import json
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

np.random.seed(42)

# ── Feature definitions ──────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "Crash Speed (km/h)",
    "Impact Angle (degrees)",
    "Driver Age",
    "Driver Experience (years)",
    "Visibility Distance (m)",
    "Vehicle Age (years)",
    "Alcohol Level (BAC%)",
]

CATEGORICAL_FEATURES = [
    "Weather Conditions",
    "Road Conditions",
    "Crash Type",
    "Vehicle Type",
    "Distraction Level",
    "Time of Day",
    "Traffic Density",
]

BINARY_FEATURES = [
    "Airbag Deployed",
    "Seatbelt Used",
    "Brake Condition",
    "Tire Condition",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES

# ── Synthetic data generation ─────────────────────────────────────────────────
def generate_samples(n, label):
    """
    Generate realistic samples for a given severity label.
    Each label has its own distribution of feature values.
    """
    rng = np.random.default_rng(hash(label) % (2**31))

    if label == "Fatal":
        speed         = rng.uniform(120, 200, n)
        angle         = rng.uniform(120, 180, n)
        driver_age    = rng.choice(list(range(16, 25)) + list(range(70, 90)), n)
        experience    = rng.uniform(0, 3, n)
        visibility    = rng.uniform(5, 40, n)
        veh_age       = rng.uniform(15, 30, n)
        alcohol       = rng.uniform(0.12, 0.30, n)
        weather       = rng.choice(["Heavy Rain", "Fog", "Snow"], n)
        road          = rng.choice(["Icy", "Snowy", "Muddy"], n)
        crash_type    = rng.choice(["Head-on", "Rollover"], n)
        veh_type      = rng.choice(["Motorcycle", "Truck"], n)
        distraction   = rng.choice(["Phone", "Eating"], n)
        time_of_day   = rng.choice(["Night", "Dusk"], n)
        traffic       = rng.choice(["Heavy", "Congested"], n)
        airbag        = rng.choice(["No", "No", "Yes"], n)   # mostly No
        seatbelt      = rng.choice(["No", "No", "Yes"], n)
        brake         = rng.choice(["Worn out", "Worn out", "Good"], n)
        tire          = rng.choice(["Worn out", "Worn out", "Good"], n)

    elif label == "Severe Injury":
        speed         = rng.uniform(80, 130, n)
        angle         = rng.uniform(60, 130, n)
        driver_age    = rng.choice(list(range(18, 30)) + list(range(60, 75)), n)
        experience    = rng.uniform(1, 8, n)
        visibility    = rng.uniform(30, 100, n)
        veh_age       = rng.uniform(8, 20, n)
        alcohol       = rng.uniform(0.05, 0.15, n)
        weather       = rng.choice(["Rain", "Fog", "Heavy Rain"], n)
        road          = rng.choice(["Wet", "Icy", "Muddy"], n)
        crash_type    = rng.choice(["Frontal", "Side", "Rollover"], n)
        veh_type      = rng.choice(["Sedan", "SUV", "Motorcycle", "Van"], n)
        distraction   = rng.choice(["Phone", "Passenger", "None"], n)
        time_of_day   = rng.choice(["Night", "Dawn", "Dusk"], n)
        traffic       = rng.choice(["Medium", "Heavy", "Congested"], n)
        airbag        = rng.choice(["Yes", "No"], n)
        seatbelt      = rng.choice(["Yes", "No"], n)
        brake         = rng.choice(["Good", "Worn out"], n)
        tire          = rng.choice(["Good", "Worn out"], n)

    else:  # Minor Injury
        speed         = rng.uniform(20, 80, n)
        angle         = rng.uniform(10, 70, n)
        driver_age    = rng.uniform(25, 65, n).astype(int)
        experience    = rng.uniform(5, 30, n)
        visibility    = rng.uniform(100, 500, n)
        veh_age       = rng.uniform(0, 10, n)
        alcohol       = rng.uniform(0, 0.05, n)
        weather       = rng.choice(["Clear", "Rain"], n, p=[0.75, 0.25])
        road          = rng.choice(["Dry", "Wet"], n, p=[0.80, 0.20])
        crash_type    = rng.choice(["Rear", "Side", "Frontal"], n)
        veh_type      = rng.choice(["Sedan", "SUV", "Van"], n)
        distraction   = rng.choice(["None", "Radio", "Passenger"], n)
        time_of_day   = rng.choice(["Day", "Dawn"], n, p=[0.85, 0.15])
        traffic       = rng.choice(["Light", "Medium"], n)
        airbag        = rng.choice(["Yes", "Yes", "No"], n)
        seatbelt      = rng.choice(["Yes", "Yes", "No"], n)
        brake         = rng.choice(["Good", "Good", "Worn out"], n)
        tire          = rng.choice(["Good", "Good", "Worn out"], n)

    df = pd.DataFrame({
        "Crash Speed (km/h)":       speed,
        "Impact Angle (degrees)":   angle,
        "Driver Age":               driver_age,
        "Driver Experience (years)": experience,
        "Visibility Distance (m)":  visibility,
        "Vehicle Age (years)":      veh_age,
        "Alcohol Level (BAC%)":     alcohol,
        "Weather Conditions":       weather,
        "Road Conditions":          road,
        "Crash Type":               crash_type,
        "Vehicle Type":             veh_type,
        "Distraction Level":        distraction,
        "Time of Day":              time_of_day,
        "Traffic Density":          traffic,
        "Airbag Deployed":          airbag,
        "Seatbelt Used":            seatbelt,
        "Brake Condition":          brake,
        "Tire Condition":           tire,
        "Severity":                 label,
    })
    return df


N_PER_CLASS = 2000  # balanced — 2000 per class = 6000 total
print("🔧 Generating synthetic training data ...")
df = pd.concat([
    generate_samples(N_PER_CLASS, "Fatal"),
    generate_samples(N_PER_CLASS, "Severe Injury"),
    generate_samples(N_PER_CLASS, "Minor Injury"),
], ignore_index=True).sample(frac=1, random_state=42).reset_index(drop=True)

print(f"  Dataset size: {len(df)} rows")
print(f"  Class distribution:\n{df['Severity'].value_counts()}")

X = df[ALL_FEATURES]
y = df["Severity"]

# ── Encode categorical / binary columns ──────────────────────────────────────
BINARY_MAP = {
    "Airbag Deployed":  {"Yes": 1, "No": 0},
    "Seatbelt Used":    {"Yes": 1, "No": 0},
    "Brake Condition":  {"Good": 1, "Worn out": 0},
    "Tire Condition":   {"Good": 1, "Worn out": 0},
}

X_enc = X.copy()
for col, mapping in BINARY_MAP.items():
    X_enc[col] = X_enc[col].map(mapping)

# One-hot encode categoricals
X_enc = pd.get_dummies(X_enc, columns=CATEGORICAL_FEATURES)

# ── Train / test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X_enc, y, test_size=0.2, random_state=42, stratify=y
)

# ── Train model ───────────────────────────────────────────────────────────────
print("\n🌲 Training RandomForest with class_weight='balanced' ...")
clf = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    class_weight="balanced",   # handles any residual imbalance
    random_state=42,
    n_jobs=-1,
)
clf.fit(X_train, y_train)

# ── Evaluate ──────────────────────────────────────────────────────────────────
y_pred = clf.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred, labels=["Fatal", "Severe Injury", "Minor Injury"]))

# ── Wrap in a thin Pipeline (stores column list) ──────────────────────────────
# We store the encoded column names so app.py can reconstruct them at predict time.
# Instead of saving the Pipeline (which clashes with the app's custom BinaryEncoder),
# we save the raw classifier + the column layout info in metadata.

# ── Save model ────────────────────────────────────────────────────────────────
MODEL_PATH    = os.path.join("models", "car_crash_model.pkl")
METADATA_PATH = os.path.join("models", "model_metadata.json")

print(f"\n💾 Saving model to {MODEL_PATH} ...")
joblib.dump(clf, MODEL_PATH)

# ── Save updated metadata ─────────────────────────────────────────────────────
metadata = {
    "model_info": {
        "model_type": "RandomForestClassifier",
        "target_classes": sorted(y.unique().tolist()),   # alphabetical: Fatal, Minor Injury, Severe Injury
        "training_date": "2025-03-13",
        "n_samples": len(df),
        "balanced": True,
    },
    "preprocessing_info": {
        "numeric_features":      NUMERIC_FEATURES,
        "categorical_features":  CATEGORICAL_FEATURES,
        "binary_features":       BINARY_FEATURES,
        "all_features":          ALL_FEATURES,
        "encoded_columns":       list(X_enc.columns),   # after get_dummies
        "binary_map":            {k: {str(vk): vv for vk, vv in v.items()} for k, v in BINARY_MAP.items()},
        "categorical_categories": {
            col: sorted(df[col].unique().tolist()) for col in CATEGORICAL_FEATURES
        },
    },
}

with open(METADATA_PATH, "w") as f:
    json.dump(metadata, f, indent=4)

print(f"💾 Saved metadata to {METADATA_PATH}")
print("\n✅ Done! Restart app.py to use the new model.")
