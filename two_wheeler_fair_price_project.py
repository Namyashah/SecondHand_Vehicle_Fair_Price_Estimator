# ================================================================
# SECOND-HAND TWO-WHEELER FAIR PRICE ESTIMATOR
# Structured-data ML + Rule-Based Repair Cost
# ================================================================

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "second_hand_two_wheeler_fair_price_dataset_18000.csv"
MODEL_PATH = BASE_DIR / "two_wheeler_fair_price_model.joblib"

# -----------------------------
# 1. LOAD AND CLEAN DATA
# -----------------------------
df = pd.read_csv(DATA_PATH, keep_default_na=False)
df = df.replace("", np.nan)

# Listing text is no longer used by this project.
df = df.drop(columns=["listing_text"], errors="ignore")

clean_map = {
    "brand": {
        "hero": "Hero",
        "HONDA": "Honda",
        "RoyalEnfield": "Royal Enfield"
    },
    "condition": {"good": "Good", "avg": "Average"},
    "fuel_type": {
        "petrol": "Petrol",
        "EV": "Electric"
    }
}

for column, mapping in clean_map.items():
    if column in df.columns:
        df[column] = df[column].replace(mapping)

# Ensure numeric values are actually numeric.
for column in ["year", "km_driven", "engine_cc", "asking_price", "market_price"]:
    df[column] = pd.to_numeric(df[column], errors="coerce")

print("Dataset shape:", df.shape)
print("\nMissing values:\n", df.isna().sum())

# -----------------------------
# 2. FEATURE ENGINEERING
# -----------------------------
df["vehicle_age"] = 2026 - df["year"]

df = df[df["market_price"].notna()]
df = df[(df["market_price"] > 5000) & (df["market_price"] < 1000000)]

# -----------------------------
# 3. QUICK EDA
# -----------------------------
print("\nTarget statistics:\n", df["market_price"].describe())

plt.figure(figsize=(8, 5))
plt.hist(df["market_price"], bins=40)
plt.title("Distribution of Used Two-Wheeler Market Price")
plt.xlabel("Market Price (INR)")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.scatter(df["km_driven"], df["market_price"], alpha=0.25)
plt.title("KM Driven vs Market Price")
plt.xlabel("KM Driven")
plt.ylabel("Market Price (INR)")
plt.tight_layout()
plt.show()

# -----------------------------
# 4. FEATURES / TARGET
# -----------------------------
target = "market_price"

# Year is used to calculate age, but is not separately passed to the model.
numeric_features = [
    "vehicle_age",
    "km_driven",
    "engine_cc",
    "asking_price"
]

categorical_features = [
    "brand",
    "model",
    "vehicle_type",
    "fuel_type",
    "owner_count",
    "location",
    "condition",
    "body_condition",
    "engine_condition",
    "tyre_condition",
    "damage_level",
    "service_history",
    "insurance_status"
]

X = df[numeric_features + categorical_features].copy()
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

# -----------------------------
# 5. PREPROCESSING
# -----------------------------
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_features),
    ("cat", categorical_pipe, categorical_features)
])

# -----------------------------
# 6. MODEL
# -----------------------------
model = RandomForestRegressor(
    n_estimators=220,
    max_depth=22,
    min_samples_leaf=2,
    max_features="sqrt",
    n_jobs=-1,
    random_state=42
)

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

print("\nTraining model...")
pipeline.fit(X_train, y_train)

# -----------------------------
# 7. EVALUATION
# -----------------------------
predictions = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")
print(f"MAE : ₹{mae:,.0f}")
print(f"RMSE: ₹{rmse:,.0f}")
print(f"R²  : {r2:.4f}")
print("===================================")

plt.figure(figsize=(7, 6))
plt.scatter(y_test, predictions, alpha=0.3)
plt.xlabel("Actual Market Price")
plt.ylabel("Predicted Market Price")
plt.title("Actual vs Predicted Price")
line_min = min(y_test.min(), predictions.min())
line_max = max(y_test.max(), predictions.max())
plt.plot([line_min, line_max], [line_min, line_max])
plt.tight_layout()
plt.show()

# -----------------------------
# 8. SAVE MODEL
# -----------------------------
joblib.dump(pipeline, MODEL_PATH)
print(f"\nUpdated model saved to: {MODEL_PATH}")

# -----------------------------
# 9. RULE-BASED REPAIR COST
# -----------------------------
DAMAGE_COST = {"None": 0, "Minor": 1500, "Moderate": 4000, "Major": 9000}
TYRE_COST = {"New": 0, "Good": 0, "Average": 700, "Worn": 2600}
BODY_COST = {"Excellent": 0, "Good": 0, "Average": 900, "Poor": 2200}
ENGINE_COST = {"Excellent": 0, "Good": 0, "Average": 1200, "Poor": 4500}
SERVICE_COST = {"Complete": 0, "Partial": 900, "Unknown": 1300}


def estimate_repair_cost(
    damage_level, tyre_condition, body_condition,
    engine_condition, service_history
):
    return (
        DAMAGE_COST.get(damage_level, 0)
        + TYRE_COST.get(tyre_condition, 0)
        + BODY_COST.get(body_condition, 0)
        + ENGINE_COST.get(engine_condition, 0)
        + SERVICE_COST.get(service_history, 0)
    )


def calculate_dealer_price(
    market_price, repair_cost, desired_profit=8000, other_cost=2000
):
    return max(0, market_price - repair_cost - desired_profit - other_cost)
