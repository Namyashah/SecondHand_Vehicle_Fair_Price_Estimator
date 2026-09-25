import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title='Two-Wheeler Fair Price Estimator', page_icon='🏍️', layout='wide')

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / 'two_wheeler_fair_price_model.joblib'

st.markdown('''
<style>
.main {background:#f6f8fb;}
.hero {padding:1.5rem 1.8rem;border-radius:18px;background:linear-gradient(135deg,#0f172a,#1d4ed8);color:white;margin-bottom:1rem;box-shadow:0 8px 25px rgba(15,23,42,.18)}
.hero h1 {margin:0;font-size:2.2rem}.hero p {margin:.4rem 0 0;opacity:.9}
.card {padding:1.25rem;border-radius:16px;background:white;border:1px solid #e2e8f0;text-align:center;box-shadow:0 5px 18px rgba(15,23,42,.08)}
.label {color:#64748b;font-size:.9rem}.value {font-size:2rem;font-weight:800;color:#0f172a}
.buy {padding:1.5rem;border-radius:18px;background:linear-gradient(135deg,#111827,#1e3a8a);color:white;text-align:center;box-shadow:0 8px 25px rgba(15,23,42,.18)}
.buyvalue {font-size:2.5rem;font-weight:800}.stButton>button {width:100%;border-radius:10px;font-weight:700;padding:.65rem}
</style>''', unsafe_allow_html=True)

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists(): return None
    return joblib.load(MODEL_PATH)

model = load_model()

st.markdown('''<div class="hero"><h1>🏍️ Two-Wheeler Fair Price Estimator</h1><p>Estimate market value, repair cost and a dealer's maximum buying price.</p></div>''', unsafe_allow_html=True)

if model is None:
    st.error('Model not found. Keep two_wheeler_fair_price_model.joblib beside app.py.')
    st.stop()
st.success('🤖 Saved ML model loaded automatically.')

DAMAGE_COST={'None':0,'Minor':1500,'Moderate':4000,'Major':9000}
TYRE_COST={'New':0,'Good':0,'Average':700,'Worn':2600}
BODY_COST={'Excellent':0,'Good':0,'Average':900,'Poor':2200}
ENGINE_COST={'Excellent':0,'Good':0,'Average':1200,'Poor':4500}
SERVICE_COST={'Complete':0,'Partial':900,'Unknown':1300}

def repair_cost(d,t,b,e,s):
    return DAMAGE_COST[d]+TYRE_COST[t]+BODY_COST[b]+ENGINE_COST[e]+SERVICE_COST[s]

def money(x): return f'₹{x:,.0f}'

with st.sidebar:
    st.header('⚙️ Dealer Settings')
    desired_profit=st.number_input('Desired Profit (₹)',0,200000,8000,500)
    other_cost=st.number_input('Other Dealer Costs (₹)',0,100000,2000,500)
    st.divider()
    st.caption('Buying price = Fair Price − Repair Cost − Other Costs − Desired Profit')

st.subheader('🏍️ Vehicle Information')

c1,c2,c3=st.columns(3)
with c1: brand=st.selectbox('Brand',['Honda','Hero','TVS','Bajaj','Yamaha','Suzuki','Royal Enfield','KTM','Kawasaki','Ather','Ola'])
models={'Honda':['Activa 6G','Activa 5G','Shine','SP 125','Dio'],'Hero':['Splendor Plus','HF Deluxe','Passion Pro','Xtreme 160R','Maestro Edge'],'TVS':['Jupiter','NTORQ 125','Apache RTR 160','Raider 125'],'Bajaj':['Pulsar 150','Pulsar 125','Platina 100','Avenger 160'],'Yamaha':['FZ V3','MT-15','R15 V3'],'Suzuki':['Access 125','Gixxer'],'Royal Enfield':['Classic 350','Bullet 350','Hunter 350'],'KTM':['Duke 200','RC 200'],'Kawasaki':['Ninja 300'],'Ather':['450X'],'Ola':['S1 Pro']}
with c2: model_name=st.selectbox('Model',models[brand])
with c3: vehicle_type=st.selectbox('Vehicle Type',['Bike','Scooter'])

c1,c2,c3=st.columns(3)
with c1:
    year=st.slider('Manufacturing Year',2010,2026,2021)
    vehicle_age=2026-year
    st.caption(f'Calculated age: **{vehicle_age} years**')
with c2: km_driven=st.number_input('KM Driven',500,250000,32000,1000)
with c3: engine_cc=st.number_input('Engine CC',0,2000,110,1,help='Use 0 for electric vehicles.')

c1,c2,c3=st.columns(3)
with c1: fuel_type=st.selectbox('Fuel Type',['Petrol','Electric'])
with c2: owner_count=st.selectbox('Owner',['1st Owner','2nd Owner','3rd Owner','4+ Owners'])
with c3: location=st.selectbox('Location',['Surat','Ahmedabad','Vadodara','Rajkot','Mumbai','Pune','Bengaluru','Delhi','Jaipur','Hyderabad','Chennai','Kolkata'])

st.subheader('🔧 Vehicle Condition')
c1,c2,c3=st.columns(3)
with c1: condition=st.selectbox('Overall Condition',['Excellent','Good','Average','Poor'])
with c2: body_condition=st.selectbox('Body Condition',['Excellent','Good','Average','Poor'])
with c3: engine_condition=st.selectbox('Engine Condition',['Excellent','Good','Average','Poor'])
c1,c2,c3=st.columns(3)
with c1: tyre_condition=st.selectbox('Tyre Condition',['New','Good','Average','Worn'])
with c2: damage_level=st.selectbox('Damage Level',['None','Minor','Moderate','Major'])
with c3: service_history=st.selectbox('Service History',['Complete','Partial','Unknown'])
c1,c2=st.columns(2)
with c1: insurance_status=st.selectbox('Insurance Status',['Valid','Expiring Soon','Expired','Unknown'])
with c2: asking_price=st.number_input('Seller Asking Price (₹)',5000,1000000,72000,1000)

st.subheader('📝 Informal Listing Description')
listing_text=st.text_area('Seller description',value='Good condition, single owner, engine is smooth, small scratch on side panel and rear tyre is getting low.',height=120)

st.divider()
if st.button('🚀 ESTIMATE FAIR PRICE',type='primary',use_container_width=True):
    X=pd.DataFrame([{'vehicle_age':vehicle_age,'km_driven':km_driven,'engine_cc':engine_cc,'asking_price':asking_price,'brand':brand,'model':model_name,'vehicle_type':vehicle_type,'fuel_type':fuel_type,'owner_count':owner_count,'location':location,'condition':condition,'body_condition':body_condition,'engine_condition':engine_condition,'tyre_condition':tyre_condition,'damage_level':damage_level,'service_history':service_history,'insurance_status':insurance_status,'listing_text':listing_text}])
    try:
        fair=float(model.predict(X)[0])
    except Exception as e:
        st.error('Prediction failed. Your saved model may still expect year as an input. Retrain the model with the updated feature list or tell me the exact error.')
        st.exception(e); st.stop()
    repairs=repair_cost(damage_level,tyre_condition,body_condition,engine_condition,service_history)
    max_buy=max(0,fair-repairs-other_cost-desired_profit)
    st.subheader('📊 Valuation Result')
    c1,c2,c3=st.columns(3)
    for col,label,val in [(c1,'Estimated Fair Market Price',fair),(c2,'Estimated Repair Cost',repairs),(c3,'Seller Asking Price',asking_price)]:
        with col: st.markdown(f'<div class="card"><div class="label">{label}</div><div class="value">{money(val)}</div></div>',unsafe_allow_html=True)
    st.write('')
    st.markdown(f'<div class="buy"><div>💰 MAXIMUM RECOMMENDED BUYING PRICE</div><div class="buyvalue">{money(max_buy)}</div><div>After repair costs, other expenses and desired profit.</div></div>',unsafe_allow_html=True)
    st.subheader('🧾 Dealer Calculation')
    breakdown=pd.DataFrame({'Component':['Estimated Fair Market Price','Estimated Repair Cost','Other Dealer Costs','Desired Profit','Maximum Buying Price'],'Amount':[fair,-repairs,-other_cost,-desired_profit,max_buy]})
    st.dataframe(breakdown.style.format({'Amount':'₹{:,.0f}'}),use_container_width=True,hide_index=True)
    if asking_price<=max_buy: st.success('✅ Asking price is within your calculated buying limit.')
    elif asking_price<=fair: st.warning('⚠️ Asking price is below market value but above your buying limit.')
    else: st.error('❌ Asking price is above the estimated fair market price.')
    with st.expander('🔍 View Input Summary'):
        st.json({'brand':brand,'model':model_name,'year':year,'vehicle_age':vehicle_age,'km_driven':km_driven,'engine_cc':engine_cc,'owner':owner_count,'location':location,'condition':condition,'damage':damage_level})

st.divider()
st.caption('🏍️ College Project • ML Price Prediction + TF-IDF NLP + Rule-Based Repair Estimation')
