"""
app.py — Crop Intelligence Dashboard
Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Crop Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Rainfall lookup ───────────────────────────────────────────────────────────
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

# ── MSP lookup (latest 2024-25 values, ₹/quintal) ────────────────────────────
# Mapped to crop_yield.csv crop names where possible
MSP_PRICES = {
    'Rice':              2300,
    'Jowar':             3371,
    'Bajra':             2625,
    'Ragi':              4290,
    'Maize':             2090,
    'Arhar/Tur':         7550,
    'Moong(Green Gram)': 8682,
    'Urad':              7400,
    'Cotton(lint)':      7121,
    'Groundnut':         6783,
    'Sunflower':         7280,
    'Soyabean':          4892,
    'Sesamum':           9267,
    'Niger seed':        8717,
    'Wheat':             2275,
    'Gram':              5440,
    'Rapeseed &Mustard': 5950,
}

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:wght@400;600;700&family=DM+Sans:wght@400;500;600&display=swap');

html, body, [class*="css"]  { font-family: 'DM Sans', sans-serif; }
h1, h2, h3                  { font-family: 'Fraunces', serif; color: #1a1a1a; }
.stApp                      { background: #f5f3ee; }

section[data-testid="stSidebar"] { background: #1c3a1c; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] div { color: #e8f0e8 !important; }
section[data-testid="stSidebar"] hr  { border-color: #2d5a2d; }

.main p, .main span { color: #1a1a1a; }

.card {
    background: white; border-radius: 14px;
    padding: 1.5rem 1.8rem;
    box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    margin-bottom: 1rem;
}
.card-green  { border-left: 5px solid #2d6a2d; }
.card-amber  { border-left: 5px solid #c8860a; }
.card-blue   { border-left: 5px solid #2471a3; }
.card-purple { border-left: 5px solid #7d3c98; }

.label { font-size: 0.72rem; text-transform: uppercase;
         letter-spacing: 0.1em; color: #888 !important; margin-bottom: 4px; }
.value { font-size: 2rem; font-weight: 700; color: #1a1a1a !important; line-height: 1.1; }
.sub   { font-size: 0.82rem; color: #aaa !important; margin-top: 4px; }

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
.msp-note {
    background: #fdf3e3; border-radius: 8px;
    padding: 0.5rem 1rem; font-size: 0.82rem;
    color: #c8860a; margin-top: 0.3rem;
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
    }

@st.cache_data
def load_raw_data():
    cd = pd.read_csv('crop_yield.csv')
    cd = cd[(cd['Yield'] > 0) & (cd['Production'] > 0) & (cd['Area'] > 0)]
    for col in ['Crop', 'State', 'Season']:
        cd[col] = cd[col].str.strip()
    crops_to_drop = ['Coconut', 'Sugarcane', 'Banana', 'Tapioca', 'Sweet potato']
    cd = cd[~cd['Crop'].isin(crops_to_drop)]
    cd['Yield_kg'] = cd['Yield'] * 1000  # convert Tonnes/Ha → Kg/Ha
    return cd

m   = load_models()
cd  = load_raw_data()
yield_ok = m['yield_rf'] is not None

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🌾 Crop Intelligence")
    st.markdown("---")
    page = st.radio("", ["🏠 Home", "📈 Yield Prediction", "🌱 Crop Recommender", "📊 Analytics"],
                    label_visibility="collapsed")
    st.markdown("---")
    st.markdown(f"{'' if yield_ok else '❌'}")
    if not yield_ok:
        st.error("Run Crop_Prediction.py first")

# ══════════════════════════════════════════════════════════════════════════════
# HOME
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("# 🌾 Crop Intelligence")
    st.markdown("#### ML-powered crop yield predictions and agricultural insights for India.")
    st.markdown("---")

    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        st.markdown(f"""
        <div class="card card-green">
            <div class="label">Dataset Coverage</div>
            <div class="value">{cd['Crop'].nunique()} Crops</div>
            <div class="sub">{cd['State'].nunique()} states · {int(cd['Crop_Year'].min())}–{int(cd['Crop_Year'].max())}</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="card card-amber">
            <div class="label">Model</div>
            <div class="value">R² 0.92</div>
            <div class="sub">Random Forest · 11 features</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="card card-blue">
            <div class="label">Total Records</div>
            <div class="value">{len(cd):,}</div>
            <div class="sub">After cleaning & outlier removal</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    col1, col2, col3 = st.columns(3, gap="large")
    with col1:
        st.markdown("""
        <div class="card card-green">
            <div class="label">Module 1</div>
            <div class="value" style="font-size:1.4rem">Yield Prediction</div>
            <div class="sub">Enter your crop, state, season, area, fertilizer and pesticide.<br>
            Get predicted yield in Kg/Ha + estimated revenue at MSP.</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="card card-blue">
            <div class="label">Module 2</div>
            <div class="value" style="font-size:1.4rem">Crop Recommender</div>
            <div class="sub">Enter your state and season.<br>
            Get top crops ranked by historical yield and estimated revenue.</div>
        </div>""", unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="card card-amber">
            <div class="label">Module 3</div>
            <div class="value" style="font-size:1.4rem">Analytics Dashboard</div>
            <div class="sub">Explore yield trends, top performing states and crops,
            seasonal patterns, and rainfall impact.</div>
        </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# YIELD PREDICTION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Yield Prediction":
    st.markdown("# 📈 Yield Prediction")
    st.markdown("Predict expected crop yield and estimated market value.")

    if not yield_ok:
        st.error("Yield model not found. Run Crop_Prediction.py first.")
        st.stop()

    le_crop  = m['yield_le_crop']
    le_state = m['yield_le_state']
    scaler   = m['yield_scaler']
    rf       = m['yield_rf']
    s_cols   = m['yield_seasons']
    f_cols   = m['yield_features']

    crop_list   = sorted(le_crop.classes_.tolist())
    state_list  = sorted(le_state.classes_.tolist())
    season_list = ['Autumn', 'Kharif', 'Rabi', 'Summer', 'Whole Year', 'Winter']

    st.markdown("---")
    c1, c2, c3 = st.columns(3, gap="large")

    with c1:
        state  = st.selectbox("State", state_list)
        avg_rf = RAINFALL.get(state, 1000.0)
        st.markdown(f'<div class="rainfall-note">🌧 Avg rainfall auto-filled: <b>{avg_rf} mm</b></div>',
                    unsafe_allow_html=True)
        crop = st.selectbox("Crop", crop_list)
        msp  = MSP_PRICES.get(crop)
        if msp:
            st.markdown(f'<div class="msp-note">💰 MSP 2024-25: <b>₹{msp:,}/quintal</b></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown('<div class="msp-note">💰 No MSP data available for this crop</div>',
                        unsafe_allow_html=True)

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

            row = {col: 0 for col in f_cols}
            row['Crop']            = crop_enc
            row['State']           = state_enc
            row['Area']            = area
            row['Annual_Rainfall'] = avg_rf
            row['Fertilizer']      = fertilizer
            row['Pesticide']       = pesticide

            for sc in s_cols:
                season_val = sc.replace('Season_', '').strip()
                row[sc] = 1 if season_val.lower() == season.lower() else 0

            input_df = pd.DataFrame([row])[f_cols]

            scaled_cols = ['Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']
            input_df[scaled_cols] = scaler.transform(input_df[scaled_cols])

            log_pred     = rf.predict(input_df)[0]
            yield_tonnes = np.expm1(log_pred)        # Tonnes/Ha
            yield_kg     = yield_tonnes * 1000        # Kg/Ha  ← THE FIX

            total_prod_tonnes = yield_tonnes * area   # total production in tonnes
            total_prod_quintal = total_prod_tonnes * 10  # 1 tonne = 10 quintals

            st.markdown("---")
            r1, r2, r3, r4 = st.columns(4, gap="large")

            with r1:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Predicted Yield</div>
                    <div class="value">{yield_kg:,.0f}</div>
                    <div class="sub">Kg per Hectare</div>
                </div>""", unsafe_allow_html=True)

            with r2:
                st.markdown(f"""
                <div class="card card-green">
                    <div class="label">Total Production</div>
                    <div class="value">{total_prod_tonnes:,.1f}</div>
                    <div class="sub">Tonnes ({area:,.0f} Ha × {yield_tonnes:.2f} T/Ha)</div>
                </div>""", unsafe_allow_html=True)

            with r3:
                if msp:
                    est_revenue = total_prod_quintal * msp
                    st.markdown(f"""
                    <div class="card card-amber">
                        <div class="label">Estimated Revenue (at MSP)</div>
                        <div class="value">₹{est_revenue/100000:,.1f}L</div>
                        <div class="sub">{total_prod_quintal:,.0f} quintals × ₹{msp:,}</div>
                    </div>""", unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="card card-amber">
                        <div class="label">Estimated Revenue</div>
                        <div class="value">N/A</div>
                        <div class="sub">No MSP data for this crop</div>
                    </div>""", unsafe_allow_html=True)

            with r4:
                st.markdown(f"""
                <div class="card card-blue">
                    <div class="label">Summary</div>
                    <div class="value" style="font-size:0.95rem; line-height:1.9">
                        {crop}<br>{state} · {season}<br>{area:,.0f} Ha
                    </div>
                </div>""", unsafe_allow_html=True)

            # ── State vs National Average comparison ──────────
        
            # Historical yield for this crop in this state
            hist = cd[(cd['Crop'] == crop) & (cd['State'] == state)].copy()
            if len(hist) > 2:
                st.markdown(f"#### Historical Yield — {crop} in {state}")
                hist_chart = hist.groupby('Crop_Year')['Yield_kg'].mean().reset_index()
                hist_chart.columns = ['Year', 'Avg Yield (Kg/Ha)']
                st.line_chart(hist_chart.set_index('Year'), use_container_width=True)

        except Exception as e:
            st.error(f"Prediction failed: {e}")

# ══════════════════════════════════════════════════════════════════════════════
# CROP RECOMMENDER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🌱 Crop Recommender":
    st.markdown("# 🌱 Crop Recommender")
    st.markdown("Based on historical yield data, find the best crops for your state and season.")

    state_list  = sorted(cd['State'].unique().tolist())
    season_list = sorted(cd['Season'].unique().tolist())

    st.markdown("---")
    c1, c2, c3 = st.columns(3, gap="large")
    with c1:
        state  = st.selectbox("Your State", state_list)
    with c2:
        season = st.selectbox("Season", season_list)
    # with c3:
    #     area   = st.number_input("Area (Ha)", min_value=0.1, value=500.0, step=50.0)

    rec_btn = st.button("🔍 Find Best Crops")

    if rec_btn:
        filtered = cd[(cd['State'] == state) & (cd['Season'] == season)]

        if len(filtered) == 0:
            st.warning(f"No historical data found for {state} in {season} season. Try a different combination.")
            st.stop()

        # Rank by median yield (more robust than mean for agricultural data)
        ranked = (filtered.groupby('Crop')
                  .agg(
                      avg_yield  = ('Yield_kg', 'mean'),
                      med_yield  = ('Yield_kg', 'median'),
                      records    = ('Yield_kg', 'count')
                  )
                  .reset_index())

        # Only include crops with at least 3 data points for reliability
        ranked = ranked[ranked['records'] >= 3].sort_values('med_yield', ascending=False)

        if len(ranked) == 0:
            st.warning("Not enough data to make reliable recommendations for this combination.")
            st.stop()

        # Add MSP and revenue
        ranked['msp']     = ranked['Crop'].map(MSP_PRICES)
        # ranked['revenue'] = ranked.apply(
        #     lambda r: (r['med_yield'] / 1000) * area * 10 * r['msp']
        #     if pd.notna(r['msp']) else None, axis=1
        # )

        top5 = ranked.head(5).reset_index(drop=True)
        top5.index += 1

        st.markdown("---")
        st.markdown(f"### 🏆 Top Crops for **{state}** — {season} Season")
        st.caption(f"Based on {len(filtered):,} historical records · Ranked by median yield")

        card_colors = ['card-green', 'card-green', 'card-amber', 'card-amber', 'card-blue']

        for i, row in top5.iterrows():
            # rev_str = f"₹{row['revenue']/100000:.1f}L est. revenue on {area:.0f} Ha" \
            #           if row['revenue'] else "No MSP data"    <div class="sub">{rev_str} · MSP: {msp_str}</div>
            # msp_str = f"₹{int(row['msp']):,}/quintal" if pd.notna(row['msp']) else "No MSP"
            st.markdown(f"""
            <div class="card {card_colors[i-1]}">
                <div style="display:flex; justify-content:space-between; align-items:left">
                    <div>
                        <div class="label">Rank {i} · {row['records']} historical records</div>
                        <div class="value" style="font-size:1.3rem">{row['Crop']}</div>
                    </div>
                    <div style="text-align:right">
                        <div class="label">Median Historical Yield</div>
                        <div class="value">{row['med_yield']:,.0f}</div>
                        <div class="sub">Kg / Ha</div>
                    </div>
                </div>
            </div>""", unsafe_allow_html=True)

        # Bar chart of top crops
        st.markdown("#### Yield Comparison")
        fig, ax = plt.subplots(figsize=(8, 3.5))
        colors  = ['#2d6a2d', '#3a8a3a', '#c8860a', '#e0a020', '#2471a3']
        bars    = ax.barh(top5['Crop'][::-1], top5['med_yield'][::-1],
                          color=colors[:len(top5)][::-1], edgecolor='white', alpha=0.9)
        for bar, val in zip(bars, top5['med_yield'][::-1]):
            ax.text(val + 20, bar.get_y() + bar.get_height()/2,
                    f'{val:,.0f} Kg/Ha', va='center', fontsize=9)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Median Yield (Kg/Ha)', fontsize=10)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Full table
        with st.expander("📋 See all crops ranked"):
            display = ranked.copy().reset_index(drop=True)
            display.index += 1
            display['med_yield'] = display['med_yield'].map('{:,.0f}'.format)
            display['avg_yield'] = display['avg_yield'].map('{:,.0f}'.format)
            #display['revenue']   = display['revenue'].apply(
            #     lambda x: f"₹{x/100000:.1f}L" if pd.notna(x) and x else 'N/A'
            # )
            display['msp'] = display['msp'].apply(
                lambda x: f"₹{int(x):,}" if pd.notna(x) else 'N/A'
            )
            display.columns = ['Crop', 'Avg Yield (Kg/Ha)', 'Median Yield (Kg/Ha)',
                                'Records','MSP']
            st.dataframe(display, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
# ANALYTICS DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Analytics":
    st.markdown("# 📊 Analytics Dashboard")
    st.markdown("Explore crop yield patterns across India.")
    st.markdown("---")

    # ── Filters ────────────────────────────────────────────
    with st.expander("🔧 Filters", expanded=False):
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            sel_states = st.multiselect("States", sorted(cd['State'].unique()),
                                         default=None, placeholder="All states")
        with fc2:
            sel_crops  = st.multiselect("Crops", sorted(cd['Crop'].unique()),
                                         default=None, placeholder="All crops")
        with fc3:
            sel_season = st.multiselect("Season", sorted(cd['Season'].unique()),
                                         default=None, placeholder="All seasons")

    fcd = cd.copy()
    if sel_states:  fcd = fcd[fcd['State'].isin(sel_states)]
    if sel_crops:   fcd = fcd[fcd['Crop'].isin(sel_crops)]
    if sel_season:  fcd = fcd[fcd['Season'].isin(sel_season)]

    if len(fcd) == 0:
        st.warning("No data matches the selected filters.")
        st.stop()

    # ── KPI row ────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4, gap="large")
    with k1:
        st.markdown(f"""
        <div class="card card-green">
            <div class="label">Avg Yield</div>
            <div class="value">{fcd['Yield_kg'].mean():,.0f}</div>
            <div class="sub">Kg / Ha</div>
        </div>""", unsafe_allow_html=True)
    with k2:
        best_crop = fcd.groupby('Crop')['Yield_kg'].median().idxmax()
        st.markdown(f"""
        <div class="card card-amber">
            <div class="label">Highest Yield Crop</div>
            <div class="value" style="font-size:1.2rem">{best_crop}</div>
            <div class="sub">{fcd.groupby('Crop')['Yield_kg'].median()[best_crop]:,.0f} Kg/Ha median</div>
        </div>""", unsafe_allow_html=True)
    with k3:
        best_state = fcd.groupby('State')['Yield_kg'].mean().idxmax()
        st.markdown(f"""
        <div class="card card-blue">
            <div class="label">Top Performing State</div>
            <div class="value" style="font-size:1.2rem">{best_state}</div>
            <div class="sub">{fcd.groupby('State')['Yield_kg'].mean()[best_state]:,.0f} Kg/Ha avg</div>
        </div>""", unsafe_allow_html=True)
    with k4:
        dom_season = fcd['Season'].value_counts().idxmax()
        st.markdown(f"""
        <div class="card card-purple">
            <div class="label">Dominant Season</div>
            <div class="value" style="font-size:1.2rem">{dom_season}</div>
            <div class="sub">{fcd['Season'].value_counts().iloc[0]:,} records</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")

    # ── Row 1: Yield over years + Season distribution ──────
    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.markdown("#### 📈 Average Yield Over Years")
        yearly = fcd.groupby('Crop_Year')['Yield_kg'].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.plot(yearly['Crop_Year'], yearly['Yield_kg'],
                color='#2d6a2d', linewidth=2.5, marker='o', markersize=4)
        ax.fill_between(yearly['Crop_Year'], yearly['Yield_kg'],
                        alpha=0.12, color='#2d6a2d')
        ax.set_xlabel('Year', fontsize=10)
        ax.set_ylabel('Avg Yield (Kg/Ha)', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col2:
        st.markdown("#### 🌾 Records by Season")
        season_counts = fcd['Season'].value_counts()
        fig, ax = plt.subplots(figsize=(7, 3.5))
        colors = ['#2d6a2d', '#c8860a', '#2471a3', '#7d3c98', '#c0392b', '#117a65']
        bars = ax.barh(season_counts.index, season_counts.values,
                       color=colors[:len(season_counts)], edgecolor='white')
        for bar, val in zip(bars, season_counts.values):
            ax.text(val + 50, bar.get_y() + bar.get_height()/2,
                    f'{val:,}', va='center', fontsize=9)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Number of Records', fontsize=10)
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Row 2: Top states + Top crops ──────────────────────
    col3, col4 = st.columns(2, gap="large")

    with col3:
        st.markdown("#### 🗺️ Top 10 States by Avg Yield")
        top_states = (fcd.groupby('State')['Yield_kg']
                      .mean().sort_values(ascending=True).tail(10))
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(top_states.index, top_states.values,
                       color='#2471a3', edgecolor='white', alpha=0.85)
        for bar, val in zip(bars, top_states.values):
            ax.text(val + 10, bar.get_y() + bar.get_height()/2,
                    f'{val:,.0f}', va='center', fontsize=8)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Avg Yield (Kg/Ha)', fontsize=10)
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col4:
        st.markdown("#### 🌱 Top 10 Crops by Median Yield")
        top_crops = (fcd.groupby('Crop')['Yield_kg']
                     .median().sort_values(ascending=True).tail(10))
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.barh(top_crops.index, top_crops.values,
                       color='#c8860a', edgecolor='white', alpha=0.85)
        for bar, val in zip(bars, top_crops.values):
            ax.text(val + 10, bar.get_y() + bar.get_height()/2,
                    f'{val:,.0f}', va='center', fontsize=8)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Median Yield (Kg/Ha)', fontsize=10)
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Row 3: Rainfall vs Yield + Crop explorer ───────────
    col5, col6 = st.columns(2, gap="large")

    with col5:
        st.markdown("#### 🌧️ Rainfall vs Yield")
        sample = fcd.sample(min(1500, len(fcd)), random_state=42)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.scatter(sample['Annual_Rainfall'], sample['Yield_kg'],
                   alpha=0.3, color='#2d6a2d', s=15, edgecolors='none')
        ax.set_xlabel('Annual Rainfall (mm)', fontsize=10)
        ax.set_ylabel('Yield (Kg/Ha)', fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'{x:,.0f}'))
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with col6:
        st.markdown("#### 🔍 Crop Deep Dive")
        selected_crop = st.selectbox("Select a crop", sorted(fcd['Crop'].unique()))
        crop_data = fcd[fcd['Crop'] == selected_crop]

        fig, ax = plt.subplots(figsize=(7, 4))
        state_yield = (crop_data.groupby('State')['Yield_kg']
                       .mean().sort_values(ascending=True).tail(8))
        ax.barh(state_yield.index, state_yield.values,
                color='#7d3c98', edgecolor='white', alpha=0.85)
        for i, (val, state) in enumerate(zip(state_yield.values, state_yield.index)):
            ax.text(val + 5, i, f'{val:,.0f}', va='center', fontsize=8)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.set_xlabel('Avg Yield (Kg/Ha)', fontsize=10)
        ax.set_title(f'{selected_crop} — Top States', fontsize=11, fontweight='bold')
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    # ── Raw data table ──────────────────────────────────────
    with st.expander("📋 View raw data"):
        show_cols = ['Crop', 'State', 'Season', 'Crop_Year', 'Area', 'Yield_kg']
        st.dataframe(
            fcd[show_cols].rename(columns={'Yield_kg': 'Yield (Kg/Ha)',
                                           'Crop_Year': 'Year'})
              .sort_values('Yield (Kg/Ha)', ascending=False)
              .reset_index(drop=True),
            use_container_width=True
        )
