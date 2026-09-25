
# ================================================================
# SECOND-HAND TWO-WHEELER FAIR PRICE ESTIMATOR
# College Project: ML + NLP + Rule-Based Repair Cost
# ================================================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# -----------------------------
# 1. LOAD DATA
# -----------------------------
DATA_PATH = "second_hand_two_wheeler_fair_price_dataset_18000.csv"
MODEL_PATH = "two_wheeler_fair_price_model.joblib"

df = pd.read_csv(DATA_PATH, keep_default_na=False)
df = df.replace("", np.nan)

# Fix intentionally messy categorical values.
clean_map = {
    "brand": {"hero": "Hero", "HONDA": "Honda", "RoyalEnfield": "Royal Enfield"},
    "condition": {"good": "Good", "avg": "Average"},
    "fuel_type": {"petrol": "Petrol", "EV": "Electric"},
}
for col, mp in clean_map.items():
    if col in df.columns:
        df[col] = df[col].replace(mp)

print("\nShape:", df.shape)
print("\nMissing values:\n", df.isna().sum())

# -----------------------------
# 2. BASIC FEATURE ENGINEERING
# -----------------------------
# Age is more useful than year alone.
df["vehicle_age"] = 2026 - df["year"]

# Keep target complete and remove impossible target values.
df = df[df["market_price"].notna()]
df = df[(df["market_price"] > 5000) & (df["market_price"] < 1000000)]

# -----------------------------
# 3. QUICK EDA
# -----------------------------
print("\nTarget statistics:")
print(df["market_price"].describe())

plt.figure(figsize=(6, 4))
plt.hist(df["market_price"], bins=40)
plt.title("Distribution of Used Two-Wheeler Market Price")
plt.xlabel("Market Price (INR)")
plt.ylabel("Number of Vehicles")
plt.tight_layout()
plt.show()

plt.figure(figsize=(6, 4))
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

text_feature = "listing_text"

X = df[numeric_features + categorical_features + [text_feature]].copy()
# TF-IDF needs strings; missing descriptions are treated as empty text.
X[text_feature] = X[text_feature].fillna("").astype(str)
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
    ("cat", categorical_pipe, categorical_features),
    ("text", TfidfVectorizer(
        max_features=2500,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    ), text_feature)
])

# -----------------------------
# 6. ML MODEL
# -----------------------------
# Random Forest gives us a strong nonlinear baseline while remaining
# understandable for a college project.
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
pred = pipeline.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
r2 = r2_score(y_test, pred)

print("\n========== MODEL RESULTS ==========")
print(f"MAE : ₹{mae:,.0f}")
print(f"RMSE: ₹{rmse:,.0f}")
print(f"R2  : {r2:.4f}")
print("===================================\n")

# Actual vs predicted
plt.figure(figsize=(7, 6))
plt.scatter(y_test, pred, alpha=0.3)
plt.xlabel("Actual Market Price")
plt.ylabel("Predicted Market Price")
plt.title("Actual vs Predicted Price")

line_min = min(y_test.min(), pred.min())
line_max = max(y_test.max(), pred.max())
plt.plot([line_min, line_max], [line_min, line_max])
plt.tight_layout()
plt.show()

# -----------------------------
# 8. RULE-BASED REPAIR COST
# -----------------------------
# This is deliberately NOT another ML model.
# It estimates reconditioning cost from inspection condition.

DAMAGE_COST = {
    "None": 0,
    "Minor": 1500,
    "Moderate": 4000,
    "Major": 9000
}

TYRE_COST = {
    "New": 0,
    "Good": 0,
    "Average": 700,
    "Worn": 2600
}

BODY_COST = {
    "Excellent": 0,
    "Good": 0,
    "Average": 900,
    "Poor": 2200
}

ENGINE_COST = {
    "Excellent": 0,
    "Good": 0,
    "Average": 1200,
    "Poor": 4500
}

SERVICE_COST = {
    "Complete": 0,
    "Partial": 900,
    "Unknown": 1300
}

def estimate_repair_cost(damage_level, tyre_condition,
                         body_condition, engine_condition,
                         service_history):

    cost = (
        DAMAGE_COST.get(damage_level, 0)
        + TYRE_COST.get(tyre_condition, 0)
        + BODY_COST.get(body_condition, 0)
        + ENGINE_COST.get(engine_condition, 0)
        + SERVICE_COST.get(service_history, 0)
    )
    return cost

# -----------------------------
# 9. DEALER BUYING PRICE
# -----------------------------
def calculate_dealer_price(market_price, repair_cost,
                           desired_profit=8000, other_cost=2000):

    maximum_buy_price = (
        market_price
        - repair_cost
        - desired_profit
        - other_cost
    )

    return max(0, maximum_buy_price)

# -----------------------------
# 10. PREDICTION FUNCTION
# -----------------------------
def predict_vehicle(vehicle):
    """
    vehicle = dictionary containing the same input columns used by the model.
    Missing values are allowed.
    """

    vehicle_df = pd.DataFrame([vehicle])
    vehicle_df[text_feature] = vehicle_df[text_feature].fillna("").astype(str)

    # Model needs vehicle_age.
    if "vehicle_age" not in vehicle_df.columns:
        vehicle_df["vehicle_age"] = 2026 - vehicle_df["year"]

    predicted_market_price = float(pipeline.predict(vehicle_df)[0])

    repair_cost = estimate_repair_cost(
        vehicle.get("damage_level", "None"),
        vehicle.get("tyre_condition", "Good"),
        vehicle.get("body_condition", "Good"),
        vehicle.get("engine_condition", "Good"),
        vehicle.get("service_history", "Complete")
    )

    max_buy_price = calculate_dealer_price(
        predicted_market_price,
        repair_cost
    )

    return {
        "estimated_market_price": round(predicted_market_price),
        "estimated_repair_cost": round(repair_cost),
        "other_dealer_cost": 2000,
        "desired_profit": 8000,
        "maximum_buy_price": round(max_buy_price)
    }

# -----------------------------
# 11. SAVE COMPLETE MODEL
# -----------------------------
joblib.dump(pipeline, MODEL_PATH)

print(f"Model saved successfully: {MODEL_PATH}")

# -----------------------------
# 12. TEST ONE VEHICLE
# -----------------------------
sample_vehicle = {
    "brand": "Honda",
    "model": "Activa 6G",
    "vehicle_type": "Scooter",
    "year": 2021,
    "km_driven": 32000,
    "engine_cc": 109,
    "fuel_type": "Petrol",
    "owner_count": "1st Owner",
    "location": "Surat",
    "condition": "Good",
    "body_condition": "Good",
    "engine_condition": "Good",
    "tyre_condition": "Average",
    "damage_level": "Minor",
    "service_history": "Complete",
    "insurance_status": "Valid",
    "listing_text": (
        "Good condition Activa, single owner, engine is smooth, "
        "small scratch on side panel and rear tyre is getting low."
    ),
    "asking_price": 72000
}

result = predict_vehicle(sample_vehicle)

print("\n========== SAMPLE VALUATION ==========")
print(f"Estimated Market Price : ₹{result['estimated_market_price']:,}")
print(f"Estimated Repair Cost  : ₹{result['estimated_repair_cost']:,}")
print(f"Other Dealer Cost      : ₹{result['other_dealer_cost']:,}")
print(f"Desired Profit         : ₹{result['desired_profit']:,}")
print("---------------------------------------")
print(f"MAXIMUM BUY PRICE      : ₹{result['maximum_buy_price']:,}")
print("=======================================\n")
