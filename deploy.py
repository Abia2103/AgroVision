"""
app.py — Crop Intelligence Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AgroVision",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Rainfall lookup (state average from training data) ───────────────────────
RAINFALL = {
    'Andhra Pradesh': 916.2, 'Arunachal Pradesh': 2615.0, 'Assam': 2096.5,
    'Bihar': 1161.0, 'Chhattisgarh': 1266.8, 'Delhi': 632.3, 'Goa': 3354.0,
    'Gujarat': 784.7, 'Haryana': 466.3, 'Himachal Pradesh': 1148.1,
    'Jammu and Kashmir': 1192.4, 'Jharkhand': 1181.5, 'Karnataka': 1182.2,
    'Kerala': 2875.0, 'Madhya Pradesh': 1003.2, 'Maharashtra': 1176.4,
    'Manipur': 1538.3, 'Meghalaya': 4039.1, 'Mizoram': 2436.4,
    'Nagaland': 1546.1, 'Odisha': 1445.3, 'Puducherry': 1433.7,
    'Punjab': 509.5, 'Sikkim': 2570.3, 'Tamil Nadu': 931.9,
    'Telangana': 995.5, 'Tripura': 2303.3, 'Uttar Pradesh': 759.1,
    'Uttarakhand': 1422.9, 'West Bengal': 1721.6
}

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@400;600;700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
h1, h2, h3                  { font-family: 'Fraunces', serif; }
.stApp                      { background: #f5f3ee; }

section[data-testid="stSidebar"] { background: #1c3a1c; }
section[data-testid="stSidebar"] * { color: #e8f0e8 !important; }
section[data-testid="stSidebar"] hr { border-color: #2d5a2d; }

.card {
    background: white;
    border-radius: 14px;
    padding: 1.5rem 1.8rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}
.card-green  { border-left: 5px solid #2d6a2d; }
.card-amber  { border-left: 5px solid #c8860a; }
.card-red    { border-left: 5px solid #c0392b; }

.label  { font-size: 0.72rem; text-transform: uppercase;
          letter-spacing: 0.1em; color: #888; margin-bottom: 4px; }
.value  { font-size: 2rem; font-weight: 700; color: #1a1a1a; line-height: 1.1; }
.sub    { font-size: 0.82rem; color: #aaa; margin-top: 4px; }

.trend-up     { color: #2d6a2d; font-size: 1.6rem; font-weight: 700; }
.trend-down   { color: #c0392b; font-size: 1.6rem; font-weight: 700; }
.trend-stable { color: #c8860a; font-size: 1.6rem; font-weight: 700; }

.stButton > button {
    background: #2d6a2d !important; color: white !important;
    border: none !important; border-radius: 8px !important;
    padding: 0.6rem 0 !important; font-size: 1rem !important;
    font-weight: 600 !important; width: 100% !important;
    margin-top: 0.5rem;
}
.stButton > button:hover { background: #1e4d1e !important; }

.rainfall-note {
    background: #eef5ee; border-radius: 8px;
    padding: 0.5rem 1rem; font-size: 0.82rem;
    color: #2d6a2d; margin-top: 0.3rem;
}
</style>
""", unsafe_allow_html=True)

# ── Load models ──────────────────────────────────────────────────────────────
MODEL_DIR = 'saved_models'

@st.cache_resource
def load_models():
    def _load(name):
        path = os.path.join(MODEL_DIR, name)
        return joblib.load(path) if os.path.exists(path) else None
    return {
        'yield_rf':       _load('yield_rf.pkl'),
        'yield_scaler':   _load('yield_scaler.pkl'),
        'yield_le_crop':  _load('yield_le_crop.pkl'),
        'yield_le_state': _load('yield_le_state.pkl'),
        'yield_seasons':  _load('yield_season_columns.pkl'),
        'yield_features': _load('yield_feature_columns.pkl'),
        'price_model':    _load('price_model.pkl'),
        'trend_clf':      _load('trend_clf.pkl'),
        'price_le_crop':  _load('price_le_crop.pkl'),
        'price_le_trend': _load('price_le_trend.pkl'),
        'price_feats':    _load('price_feature_names.pkl'),
        'price_data':     pd.read_csv(os.path.join(MODEL_DIR, 'price_data.csv'))
                          if os.path.exists(os.path.join(MODEL_DIR, 'price_data.csv'))
                          else None,
    }

m = load_models()
yield_ok = m['yield_rf'] is not None
price_ok = m['price_model'] is not None

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌾 AgroVision")
    st.markdown("---")
    page = st.radio("", [" Home", " Yield Prediction", " Price & Trend"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"{'' if yield_ok else '❌'} Yield model")
    st.markdown(f"{'' if price_ok else '❌'} Price model")
    if not yield_ok or not price_ok:
        st.error("Run your training scripts and check saved_models/")

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == " Home":
    st.markdown("# 🌾 AgroVision")
    st.markdown("#### ML-powered yield and price predictions for Indian agriculture.")
    st.markdown("---")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.markdown("""
        <div class="card card-green">
            <div class="label">Module 1</div>
            <div class="value" style="font-size:1.4rem">Yield Prediction</div>
            <div class="sub">Random Forest · R² 0.92<br>
            Inputs: Crop, State, Season, Area, Fertilizer, Pesticide</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card card-amber">
            <div class="label">Module 2</div>
            <div class="value" style="font-size:1.4rem">Price & Trend</div>
            <div class="sub">Linear Regression · MSP data 2013–2024<br>
            Inputs: Crop, Target Year</div>
        </div>""", unsafe_allow_html=True)
    st.markdown("Use the **sidebar** to navigate between modules.")

# ══════════════════════════════════════════════════════════════════════════════
# YIELD PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == " Yield Prediction":
    st.markdown("#  Yield Prediction")
    st.markdown("Predict expected crop yield based on your farming inputs.")

    if not yield_ok:
        st.error("Yield model not found. Run Crop_Prediction.py first.")
        st.stop()

    le_crop    = m['yield_le_crop']
    le_state   = m['yield_le_state']
    scaler     = m['yield_scaler']
    rf         = m['yield_rf']
    s_cols     = m['yield_seasons']     # e.g. ['Season_Kharif', 'Season_Rabi', ...]
    f_cols     = m['yield_features']    # exact column order model was trained on

    crop_list   = sorted(le_crop.classes_.tolist())
    state_list  = sorted(le_state.classes_.tolist())
    season_list = ['Autumn', 'Kharif', 'Rabi', 'Summer', 'Whole Year', 'Winter']

    st.markdown("---")
    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        state  = st.selectbox("State", state_list)
        avg_rf = RAINFALL.get(state, 1000.0)
        st.markdown(f'<div class="rainfall-note">🌧 Avg rainfall used: <b>{avg_rf} mm</b></div>',
                    unsafe_allow_html=True)
        crop   = st.selectbox("Crop", crop_list)

    with c2:
        season     = st.selectbox("Season", season_list)
        area       = st.number_input("Area (Ha)", min_value=0.1, value=500.0, step=50.0)

    with c3:
        fertilizer = st.number_input("Fertilizer (Kg)", min_value=0.0, value=5000.0, step=500.0)
        pesticide  = st.number_input("Pesticide (Kg)", min_value=0.0, value=500.0, step=50.0)

    st.markdown("")
    predict_btn = st.button(" Predict Yield")

    if predict_btn:
        try:
            crop_enc  = le_crop.transform([crop])[0]
            state_enc = le_state.transform([state])[0]

            # Build row with all feature columns set to 0 first
            row = {col: 0 for col in f_cols}
            row['Crop']             = crop_enc
            row['State']            = state_enc
            row['Area']             = area
            row['Annual_Rainfall']  = avg_rf
            row['Fertilizer']       = fertilizer
            row['Pesticide']        = pesticide

            # Set the correct season dummy to 1
            # Season dummies are like 'Season_Kharif', 'Season_Rabi' etc.
            # drop_first=True means one season is the reference (all zeros)
            for sc in s_cols:
                season_val = sc.replace('Season_', '').strip()
                row[sc] = 1 if season_val.lower() == season.lower() else 0

            input_df = pd.DataFrame([row])[f_cols]

            # Scale numeric columns (same ones used in training)
            scaled_cols = ['Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
            input_df[scaled_cols] = scaler.transform(input_df[scaled_cols])

            log_pred  = rf.predict(input_df)[0]
            predicted = np.expm1(log_pred)

            st.markdown("---")
            r1, r2, r3 = st.columns(3, gap="large")
            with r1:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Predicted Yield</div>
                    <div class="value">{predicted:,.0f}</div>
                    <div class="sub">Kg per Hectare</div>
                </div>""", unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Total Estimated Production</div>
                    <div class="value">{predicted * area / 1000:,.1f}</div>
                    <div class="sub">Tonnes (yield × area)</div>
                </div>""", unsafe_allow_html=True)
            with r3:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Inputs Summary</div>
                    <div class="value" style="font-size:1rem; line-height:1.8">
                        {crop} · {state}<br>
                        {season} · {area:,.0f} Ha<br>
                        🌧 {avg_rf} mm rainfall
                    </div>
                </div>""", unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# PRICE & TREND
# ══════════════════════════════════════════════════════════════════════════════
elif page == " Price & Trend":
    st.markdown("#  Price & Trend Prediction")
    st.markdown("Predict next-year MSP (₹/quintal) and price direction.")

    if not price_ok:
        st.error("Price model not found. Run Price_Prediction.py first.")
        st.stop()

    price_model = m['price_model']
    trend_clf   = m['trend_clf']
    le_price    = m['price_le_crop']
    le_trend    = m['price_le_trend']
    feats       = m['price_feats']
    df          = m['price_data']

    crop_list = sorted(df['Crop'].unique().tolist()) if df is not None else list(le_price.classes_)

    st.markdown("---")
    pc1, pc2 = st.columns(2, gap="large")
    with pc1:
        crop_name = st.selectbox("Crop", crop_list)
    with pc2:
        target_year = st.slider("Predict for Year", min_value=2025, max_value=2030, value=2025)

    predict_btn2 = st.button(" Predict Price & Trend")

    if predict_btn2:
        try:
            crop_data  = df[df['Crop'] == crop_name].sort_values('Year')
            last_row   = crop_data.iloc[-1]
            last_msp   = float(last_row['MSP'])
            last_year  = int(last_row['Year'])

            crop_enc   = le_price.transform([crop_name])[0]

            # Build features — depends on what your Price_Prediction.py used
            # If it used lag features:
            feat_dict = {'Crop_encoded': crop_enc, 'Year': target_year,
                         'Years_since_base': target_year - 2013}
            # Add lag features if they exist in feats
            if 'MSP_lag1' in feats:
                feat_dict['MSP_lag1']     = last_msp
                feat_dict['MSP_lag2']     = float(crop_data.iloc[-2]['MSP']) if len(crop_data) >= 2 else last_msp
                feat_dict['MSP_rolling2'] = float(crop_data.tail(2)['MSP'].mean())

            feat = pd.DataFrame([feat_dict])[feats]

            pred_price = float(price_model.predict(feat)[0])
            trend_enc  = trend_clf.predict(feat)[0]
            pred_trend = le_trend.inverse_transform([trend_enc])[0]
            pct_change = (pred_price - last_msp) / last_msp * 100
            delta_sign = "+" if pct_change >= 0 else ""

            trend_icon  = {"Up": "📈", "Down": "📉", "Stable": "➡️"}.get(pred_trend, "")
            trend_class = {"Up": "trend-up", "Down": "trend-down",
                           "Stable": "trend-stable"}.get(pred_trend, "")
            card_color  = {"Up": "card-green", "Down": "card-red",
                           "Stable": "card-amber"}.get(pred_trend, "card-green")

            st.markdown("---")
            r1, r2, r3 = st.columns(3, gap="large")
            with r1:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Last Known MSP ({last_year})</div>
                    <div class="value">₹{last_msp:,.0f}</div>
                    <div class="sub">per quintal</div>
                </div>""", unsafe_allow_html=True)
            with r2:
                st.markdown(f"""
                <div class="card {card_color}">
                    <div class="label">Predicted MSP ({target_year})</div>
                    <div class="value">₹{pred_price:,.0f}</div>
                    <div class="sub">{delta_sign}{pct_change:.1f}% vs last known</div>
                </div>""", unsafe_allow_html=True)
            with r3:
                st.markdown(f"""
                <div class="card {card_color}">
                    <div class="label">Price Trend</div>
                    <div class="{trend_class}">{trend_icon} {pred_trend}</div>
                    <div class="sub">Expected direction for {target_year}</div>
                </div>""", unsafe_allow_html=True)

            # Chart
            if df is not None:
                st.markdown("#### MSP History + Prediction")
                hist    = crop_data[['Year', 'MSP']].copy()
                future  = pd.DataFrame({'Year': [target_year], 'MSP': [pred_price]})
                chart   = pd.concat([hist, future]).set_index('Year')
                st.line_chart(chart, use_container_width=True)

            # Table
            with st.expander("📊 Full MSP history"):
                show = crop_data[['Year', 'MSP']].copy()
                show['YoY Growth (%)'] = show['MSP'].pct_change() * 100
                show.columns = ['Year', 'MSP (₹/quintal)', 'YoY Growth (%)']
                st.dataframe(
                    show.set_index('Year').style.format(
                        {'MSP (₹/quintal)': '₹{:.0f}', 'YoY Growth (%)': '{:.1f}%'}
                    ), use_container_width=True
                )

        except Exception as e:
            st.error(f"Prediction failed: {e}")
