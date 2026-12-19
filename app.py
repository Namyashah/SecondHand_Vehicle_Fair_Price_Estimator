import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import sklearn
import joblib

st.write("Scikit-learn version:", sklearn.__version__)
st.write("Joblib version:", joblib.__version__)

st.set_page_config(
    page_title="Two-Wheeler Fair Price Estimator",
    page_icon="🏍️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "two_wheeler_fair_price_model.joblib"

st.markdown("""
<style>
.stApp {background: #f5f7fb;}
/* Hide heading anchor/link icons throughout the app */
[data-testid="stHeaderActionElements"] {
    display: none !important;
}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
.hero {
    padding: 1.35rem 1.7rem;
    border-radius: 18px;
    background: linear-gradient(125deg, #0f172a, #1d4ed8);
    color: white;
    margin-bottom: 1.25rem;
}
.hero h1 {margin: 0; font-size: 2rem;}
.hero p {margin: .35rem 0 0; opacity: .9;}
.result-card {
    padding: 1.1rem;
    border-radius: 14px;
    background: white;
    border: 1px solid #e2e8f0;
    text-align: center;
}
.result-label {color: #64748b; font-size: .88rem;}
.result-value {font-size: 1.8rem; font-weight: 800; color: #0f172a;}
.buy-card {
    padding: 1.4rem;
    border-radius: 16px;
    background: linear-gradient(125deg, #111827, #1e3a8a);
    color: white;
    text-align: center;
}
.buy-value {font-size: 2.35rem; font-weight: 800;}
.stButton > button {border-radius: 10px; font-weight: 700; min-height: 2.8rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


model = load_model()

st.markdown("""
<div class="hero">
    <h1>🏍️ Two-Wheeler Fair Price Estimator</h1>
    <p>Estimate fair market value, repair cost and your maximum buying price.</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("Model not found. Keep the model file in the same folder as app.py.")
    st.stop()


# -----------------------------
# PRICE / REPAIR HELPERS
# -----------------------------
DAMAGE_COST = {"None": 0, "Minor": 1500, "Moderate": 4000, "Major": 9000}
TYRE_COST = {"New": 0, "Good": 0, "Average": 700, "Worn": 2600}
BODY_COST = {"Excellent": 0, "Good": 0, "Average": 900, "Poor": 2200}
ENGINE_COST = {"Excellent": 0, "Good": 0, "Average": 1200, "Poor": 4500}
SERVICE_COST = {"Complete": 0, "Partial": 900, "Unknown": 1300}


def repair_cost(damage, tyre, body, engine, service):
    return (
        DAMAGE_COST[damage] + TYRE_COST[tyre] + BODY_COST[body]
        + ENGINE_COST[engine] + SERVICE_COST[service]
    )


def money(value):
    return f"₹{value:,.0f}"


# -----------------------------
# DYNAMIC VEHICLE RULES
# -----------------------------
MODELS = {
    "Honda": ["Activa 6G", "Activa 5G", "Shine", "SP 125", "Dio"],
    "Hero": ["Splendor Plus", "HF Deluxe", "Passion Pro", "Xtreme 160R", "Maestro Edge"],
    "TVS": ["Jupiter", "NTORQ 125", "Apache RTR 160", "Raider 125"],
    "Bajaj": ["Pulsar 150", "Pulsar 125", "Platina 100", "Avenger 160"],
    "Yamaha": ["FZ V3", "MT-15", "R15 V3"],
    "Suzuki": ["Access 125", "Gixxer"],
    "Royal Enfield": ["Classic 350", "Bullet 350", "Hunter 350"],
    "KTM": ["Duke 200", "RC 200"],
    "Kawasaki": ["Ninja 300"],
    "Ather": ["450X"],
    "Ola": ["S1 Pro"]
}

BIKE_ONLY_BRANDS = {"Royal Enfield", "KTM", "Kawasaki"}
SCOOTER_ONLY_BRANDS = {"Ather", "Ola"}
ELECTRIC_BRANDS = {"Ather", "Ola"}
BRANDS = list(MODELS.keys())

# The dataset engine CC range is 97–349 CC. Rounded outward to
# a convenient range, with the requested increment of 10.
CC_MIN = 90
CC_MAX = 350
CC_STEP = 10
CC_DEFAULT = 110


def apply_brand_defaults():
    selected_brand = st.session_state.brand
    if selected_brand in BIKE_ONLY_BRANDS:
        st.session_state.vehicle_type = "Bike"
    elif selected_brand in SCOOTER_ONLY_BRANDS:
        st.session_state.vehicle_type = "Scooter"

    if selected_brand in ELECTRIC_BRANDS:
        st.session_state.fuel_type = "Electric"
        st.session_state.engine_cc = 0
    else:
        st.session_state.fuel_type = "Petrol"
        if st.session_state.get("engine_cc", 0) == 0:
            st.session_state.engine_cc = CC_DEFAULT

    available_models = MODELS[selected_brand]
    if st.session_state.get("model_name") not in available_models:
        st.session_state.model_name = available_models[0]


def apply_fuel_defaults():
    if st.session_state.fuel_type == "Electric":
        st.session_state.engine_cc = 0
    elif st.session_state.get("engine_cc", 0) == 0:
        st.session_state.engine_cc = CC_DEFAULT


# Initialize widget state before rendering widgets.
defaults = {
    "brand": "Honda",
    "model_name": "Activa 6G",
    "vehicle_type": "Scooter",
    "fuel_type": "Petrol",
    "engine_cc": CC_DEFAULT,
    "desired_profit": 8000,
    "other_cost": 2000
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# -----------------------------
# DEALER SETTINGS - FORM
# -----------------------------
with st.sidebar:

    @st.fragment
    def dealer_settings():

        st.header("⚙️ Dealer Settings")

        with st.form("dealer_settings_form"):

            st.number_input(
                "Desired Profit (₹)",
                min_value=0,
                max_value=200000,
                step=500,
                key="desired_profit"
            )

            st.number_input(
                "Other Dealer Costs (₹)",
                min_value=0,
                max_value=100000,
                step=500,
                key="other_cost"
            )

            apply_dealer_settings = st.form_submit_button(
                "Apply Dealer Settings",
                use_container_width=True
            )

        st.caption(
            "Buying price = Fair Price − Repair Cost − "
            "Other Costs − Desired Profit"
        )

        if apply_dealer_settings:
            st.success("Dealer settings applied.")

    dealer_settings()


# -----------------------------
# VEHICLE INPUTS
# -----------------------------
st.subheader("🏍️ Vehicle Information")

col1, col2, col3 = st.columns(3)
with col1:
    brand = st.selectbox(
        "Brand", BRANDS, key="brand", on_change=apply_brand_defaults
    )

with col2:
    model_name = st.selectbox(
        "Model", MODELS[brand], key="model_name"
    )

with col3:
    if brand in BIKE_ONLY_BRANDS:
        vehicle_options = ["Bike"]
        vehicle_disabled = True
    elif brand in SCOOTER_ONLY_BRANDS:
        vehicle_options = ["Scooter"]
        vehicle_disabled = True
    else:
        vehicle_options = ["Bike", "Scooter"]
        vehicle_disabled = False

    vehicle_type = st.selectbox(
        "Vehicle Type",
        vehicle_options,
        key="vehicle_type",
        disabled=vehicle_disabled
    )

col1, col2, col3 = st.columns(3)
with col1:
    year = st.slider("Manufacturing Year", 2010, 2026, 2021)
    vehicle_age = 2026 - year
    st.caption(f"Calculated vehicle age: **{vehicle_age} years**")

with col2:
    km_driven = st.number_input(
        "KM Driven", min_value=500, max_value=250000,
        value=32000, step=1000
    )

with col3:
    electric_brand = brand in ELECTRIC_BRANDS
    engine_cc = st.number_input(
        "Engine CC",
        min_value=0 if st.session_state.fuel_type == "Electric" else CC_MIN,
        max_value=0 if st.session_state.fuel_type == "Electric" else CC_MAX,
        step=CC_STEP,
        key="engine_cc",
        disabled=(st.session_state.fuel_type == "Electric"),
        help=(
            "Electric vehicles do not have engine CC; this value is fixed at 0."
            if st.session_state.fuel_type == "Electric"
            else f"Select between {CC_MIN} and {CC_MAX} CC in increments of {CC_STEP}."
        )
    )
    if st.session_state.fuel_type == "Electric":
        st.caption("⚡ Electric vehicle: CC is fixed at 0.")

col1, col2, col3 = st.columns(3)
with col1:
    fuel_type = st.selectbox(
        "Fuel Type",
        ["Petrol", "Electric"],
        key="fuel_type",
        on_change=apply_fuel_defaults,
        disabled=(brand in ELECTRIC_BRANDS)
    )

with col2:
    owner_count = st.selectbox(
        "Owner", ["1st Owner", "2nd Owner"]
    )

with col3:
    location = st.selectbox(
        "Location",
        ["Surat", "Ahmedabad", "Vadodara", "Rajkot", "Mumbai", "Pune",
         "Bengaluru", "Delhi", "Jaipur", "Hyderabad", "Chennai", "Kolkata"]
    )

st.subheader("🔧 Vehicle Condition")
col1, col2, col3 = st.columns(3)
with col1:
    condition = st.selectbox("Overall Condition", ["Excellent", "Good", "Average", "Poor"])
with col2:
    body_condition = st.selectbox("Body Condition", ["Excellent", "Good", "Average", "Poor"])
with col3:
    engine_condition = st.selectbox("Engine Condition", ["Excellent", "Good", "Average", "Poor"])

col1, col2, col3 = st.columns(3)
with col1:
    tyre_condition = st.selectbox("Tyre Condition", ["New", "Good", "Average", "Worn"])
with col2:
    damage_level = st.selectbox("Damage Level", ["None", "Minor", "Moderate", "Major"])
with col3:
    service_history = st.selectbox("Service History", ["Complete", "Partial", "Unknown"])

col1, col2 = st.columns(2)
with col1:
    insurance_status = st.selectbox("Insurance Status", ["Valid", "Expiring Soon", "Expired", "Unknown"])
with col2:
    asking_price = st.number_input(
        "Seller Asking Price (₹)", min_value=5000, max_value=1000000,
        value=72000, step=1000
    )

st.divider()
estimate_clicked = st.button(
    "🚀 ESTIMATE FAIR PRICE", type="primary", use_container_width=True
)

if estimate_clicked:
    input_data = pd.DataFrame([{
        "vehicle_age": vehicle_age,
        "km_driven": km_driven,
        "engine_cc": engine_cc,
        "asking_price": asking_price,
        "brand": brand,
        "model": model_name,
        "vehicle_type": vehicle_type,
        "fuel_type": fuel_type,
        "owner_count": owner_count,
        "location": location,
        "condition": condition,
        "body_condition": body_condition,
        "engine_condition": engine_condition,
        "tyre_condition": tyre_condition,
        "damage_level": damage_level,
        "service_history": service_history,
        "insurance_status": insurance_status
    }])

    try:
        fair_price = float(model.predict(input_data)[0])
    except Exception as error:
        st.error("Prediction failed. Check that the saved model was retrained with the updated training script.")
        st.exception(error)
        st.stop()

    repairs = repair_cost(
        damage_level, tyre_condition, body_condition,
        engine_condition, service_history
    )
    max_buy = max(
        0,
        fair_price - repairs - st.session_state.other_cost
        - st.session_state.desired_profit
    )

    st.subheader("📊 Valuation Result")
    c1, c2, c3 = st.columns(3)
    results = [
        (c1, "Estimated Fair Market Price", fair_price),
        (c2, "Estimated Repair Cost", repairs),
        (c3, "Seller Asking Price", asking_price)
    ]
    for column, label, value in results:
        with column:
            st.markdown(
                f'<div class="result-card"><div class="result-label">{label}</div>'
                f'<div class="result-value">{money(value)}</div></div>',
                unsafe_allow_html=True
            )

    st.write("")
    st.markdown(
        f'<div class="buy-card"><div>💰 MAXIMUM RECOMMENDED BUYING PRICE</div>'
        f'<div class="buy-value">{money(max_buy)}</div>'
        f'<div>After repairs, other expenses and desired profit.</div></div>',
        unsafe_allow_html=True
    )

    st.subheader("🧾 Dealer Calculation")
    breakdown = pd.DataFrame({
        "Component": [
            "Estimated Fair Market Price", "Estimated Repair Cost",
            "Other Dealer Costs", "Desired Profit", "Maximum Buying Price"
        ],
        "Amount": [
            fair_price, -repairs, -st.session_state.other_cost,
            -st.session_state.desired_profit, max_buy
        ]
    })
    st.dataframe(
        breakdown.style.format({"Amount": "₹{:,.0f}"}),
        use_container_width=True,
        hide_index=True
    )

    if asking_price <= max_buy:
        st.success("✅ Asking price is within your calculated buying limit.")
    elif asking_price <= fair_price:
        st.warning("⚠️ Asking price is below market value but above your buying limit.")
    else:
        st.error("❌ Asking price is above the estimated fair market price.")

    with st.expander("View vehicle input summary"):
        st.json({
            "brand": brand,
            "model": model_name,
            "vehicle_type": vehicle_type,
            "fuel_type": fuel_type,
            "year": year,
            "vehicle_age": vehicle_age,
            "km_driven": km_driven,
            "engine_cc": engine_cc,
            "owner": owner_count,
            "location": location,
            "condition": condition,
            "damage": damage_level
        })

st.caption("College Project • Structured ML Price Prediction + Rule-Based Repair Estimation")
