"""
Streamlit app: Ozone Production Efficiency (OPE) ML Surrogate
================================================================
Interactive front-end for the XGBoost OPE surrogate model trained in
src/step12_13_ml_surrogate.py. Lets a user set raw meteorological /
atmospheric-composition inputs (the same inputs the underlying CDS/ADS
box model consumes) and get an instant OPE prediction, 
without re-running the full kinetic chain (Arrhenius rates, photolysis, 
number-density conversions) by hand.

Run locally:
    streamlit run app/app.py

Deployment: see README.md for Streamlit Community Cloud instructions.
"""
import json
import os
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import plotly.graph_objects as go

# ==========================================
# 1. PAGE CONFIG & UI STYLING
# ==========================================
st.set_page_config(page_title='OPE Surrogate Model — Kaduna Region', page_icon='🌤️', layout='wide')

# Custom CSS to improve visual appeal without changing the core layout
st.markdown("""
    <style>
    .main .block-container { padding-top: 2rem; max-width: 1200px; }
    .stMetric { background-color: #f8f9fa; padding: 20px; border-radius: 10px; border: 1px solid #e9ecef; }
    h1, h2, h3, h4 { color: #1e3d59; }
    .stTabs [data-baseweb="tab-list"] { gap: 24px; border-bottom: 2px solid #f0f2f6; }
    .stTabs [data-baseweb="tab"] { height: 50px; font-weight: 600; font-size: 16px; }
    hr { margin-top: 2rem; margin-bottom: 2rem; }
    </style>
""", unsafe_allow_html=True)

# ==========================================
# 2. CONSTANTS & RANGES
# ==========================================
FEATURE_COLS = [
    't_era5_925hPa_K', 'rh_era5_925hPa_pct', 'q_era5_925hPa_kgkg',
    'u_era5_925hPa_ms', 'v_era5_925hPa_ms', 'w_era5_925hPa_Pas', 'z_era5_925hPa_m2s2',
    'go3_ml60', 'no2_ml60', 'no_ml60', 'co_ml60', 'hcho_ml60', 'oh_ml60',
    'so2_ml60', 'c5h8_ml60', 'ch4_c_ml60',
    'aermr09_ml60', 'aermr04_ml60', 'aermr11_ml60',
    'AOD550_true_CAMS', 'SZA_deg',
    'latitude', 'longitude', 'month_sin', 'month_cos'
]

FEATURE_LABELS = {
    't_era5_925hPa_K': 'Temperature @925hPa (K)',
    'rh_era5_925hPa_pct': 'Relative humidity (%)',
    'q_era5_925hPa_kgkg': 'Specific humidity (kg/kg)',
    'u_era5_925hPa_ms': 'Zonal wind u (m/s)',
    'v_era5_925hPa_ms': 'Meridional wind v (m/s)',
    'w_era5_925hPa_Pas': 'Vertical velocity w (Pa/s)',
    'z_era5_925hPa_m2s2': 'Geopotential z (m2/s2)',
    'go3_ml60': 'Ozone mmr (kg/kg)',
    'no2_ml60': 'NO2 mmr (kg/kg)',
    'no_ml60': 'NO mmr (kg/kg)',
    'co_ml60': 'CO mmr (kg/kg)',
    'hcho_ml60': 'HCHO mmr (kg/kg)',
    'oh_ml60': 'OH mmr (kg/kg)',
    'so2_ml60': 'SO2 mmr (kg/kg)',
    'c5h8_ml60': 'Isoprene (C5H8) mmr (kg/kg)',
    'ch4_c_ml60': 'CH4 mmr (kg/kg)',
    'aermr09_ml60': 'Black carbon (hydrophilic) mmr (kg/kg)',
    'aermr04_ml60': 'Dust (0.03-0.55um) mmr (kg/kg)',
    'aermr11_ml60': 'Sulphate mmr (kg/kg)',
    'AOD550_true_CAMS': 'True AOD550',
    'SZA_deg': 'Solar zenith angle (deg)',
    'latitude': 'Latitude (deg N)',
    'longitude': 'Longitude (deg E)',
    'month_sin': 'Seasonality (Month Sine)',
    'month_cos': 'Seasonality (Month Cosine)'
}

# Scientific explanations for the interactive feature importance section
DRIVER_EXPLANATIONS = {
    'Temperature @925hPa (K)': 'Temperature exponentially accelerates chemical reaction rates (Arrhenius kinetics) and drives higher biogenic emissions (like isoprene), strongly fueling ozone production.',
    'Relative humidity (%)': 'Moisture in the air is the primary source of the Hydroxyl radical (OH). Sunlight breaks ozone into O(1D), which reacts with water vapor to create OH, the "detergent" that kicks off the ozone production cycle.',
    'Specific humidity (kg/kg)': 'Absolute moisture content dictates how much water vapor is available to react with excited oxygen O(1D) to form OH radicals, the starting engine for VOC oxidation.',
    'Zonal wind u (m/s)': 'East-west wind speeds govern the transport and dispersion of ozone precursors (NOx and VOCs). Stagnant air allows precursors to cook in the sun, spiking OPE.',
    'Meridional wind v (m/s)': 'North-south wind speeds affect whether clean or polluted air masses are being advected into the region, changing the baseline precursor ratios.',
    'Vertical velocity w (Pa/s)': 'Vertical winds dictate atmospheric mixing. Downward subsidence traps pollutants near the surface, while updrafts vent them away.',
    'Geopotential z (m2/s2)': 'Geopotential height relates to atmospheric pressure systems. High-pressure systems typically bring clear skies, stagnation, and heat—perfect for ozone formation.',
    'Ozone mmr (kg/kg)': 'Background ozone itself influences further chemistry. It acts as the source for O(1D) radicals when struck by UV light, indirectly driving further oxidation.',
    'NO2 mmr (kg/kg)': 'Nitrogen Dioxide is the direct precursor to tropospheric ozone. Sunlight breaks NO2 into NO and a free Oxygen atom, which immediately attaches to O2 to form O3.',
    'NO mmr (kg/kg)': 'Nitric Oxide reacts rapidly with ozone to form NO2, or with peroxy radicals. The balance of NO to NO2 is the absolute core of the OPE cycle.',
    'CO mmr (kg/kg)': 'Carbon Monoxide acts as a simple "fuel". When OH oxidizes CO, it produces HO2 radicals, which then convert NO back to NO2, creating ozone.',
    'HCHO mmr (kg/kg)': 'Formaldehyde is a highly reactive intermediate gas. Sunlight breaks it apart to immediately yield peroxy radicals, rapidly accelerating ozone production.',
    'OH mmr (kg/kg)': 'The Hydroxyl radical (OH) is the atmosphere\'s primary oxidizer. It dictates how fast VOCs break down, setting the "speed limit" for the entire ozone production chain.',
    'SO2 mmr (kg/kg)': 'Sulfur Dioxide interacts with the OH radical and forms aerosols. While not a primary O3 driver, its presence heavily dictates the oxidation capacity of the atmosphere.',
    'Isoprene (C5H8) mmr (kg/kg)': 'Isoprene is a highly reactive biogenic compound emitted by vegetation. In the presence of NOx, it is the primary "fuel" for explosive ozone production.',
    'CH4 mmr (kg/kg)': 'Methane is a long-lived greenhouse gas and a very slow-reacting VOC. It provides a steady, global baseline of peroxy radicals for ozone production.',
    'Black carbon (hydrophilic) mmr (kg/kg)': 'Black carbon absorbs sunlight, warming the surrounding air and reducing the UV light available for photolysis at the surface, which suppresses OPE.',
    'Dust (0.03-0.55um) mmr (kg/kg)': 'Dust particles scatter and absorb solar radiation, altering the photolysis rates (j-values) critical for driving the NO2 -> O3 reaction.',
    'Sulphate mmr (kg/kg)': 'Sulfate aerosols scatter sunlight efficiently, cooling the surface and reducing the UV radiation needed to drive ozone-forming photochemical reactions.',
    'True AOD550': 'Aerosol Optical Depth measures how much sunlight is blocked by airborne particles. High AOD reduces photolysis rates, directly slowing down the ozone production engine.',
    'Solar zenith angle (deg)': 'The angle of the sun determines the intensity of incoming UV radiation. A lower angle (midday) maximizes photolysis rates, driving the photochemical OPE engine at peak speed.',
    'Latitude (deg N)': 'Latitude dictates the baseline solar zenith angle and seasonal shifts, defining the overall solar energy available for photochemistry.',
    'Longitude (deg E)': 'Longitude captures spatial variations in the grid box, acting as a proxy for fixed geographic emission sources or terrain differences.',
    'Seasonality (Month Sine)': 'Captures the cyclical shift in seasons, differentiating between the dry, dusty Harmattan and the wet, cloudy monsoon which drastically alters emissions.',
    'Seasonality (Month Cosine)': 'Captures the cyclical shift in seasons, differentiating between the dry, dusty Harmattan and the wet, cloudy monsoon which drastically alters emissions.'
}

RANGES = {
    't_era5_925hPa_K': (291.5, 305.0, 298.4, 0.1, '%.1f'),
    'rh_era5_925hPa_pct': (10.0, 91.5, 51.4, 0.5, '%.1f'),
    'q_era5_925hPa_kgkg': (0.0023, 0.0167, 0.0106, 0.0001, '%.4f'),
    'u_era5_925hPa_ms': (-10.2, 5.8, -1.0, 0.1, '%.1f'),
    'v_era5_925hPa_ms': (-5.7, 4.9, 0.2, 0.1, '%.1f'),
    'w_era5_925hPa_Pas': (-0.19, 0.50, 0.02, 0.01, '%.2f'),
    'z_era5_925hPa_m2s2': (7350.0, 7970.0, 7634.0, 5.0, '%.0f'),
    'go3_ml60': (2.9e-8, 7.1e-8, 4.9e-8, 1e-9, '%.2e'),
    'no2_ml60': (1.4e-9, 1.7e-8, 4.9e-9, 1e-10, '%.2e'),
    'no_ml60': (3.8e-11, 1.9e-9, 2.1e-10, 1e-11, '%.2e'),
    'co_ml60': (2.0e-7, 8.9e-7, 3.7e-7, 1e-8, '%.2e'),
    'hcho_ml60': (1.9e-9, 7.6e-9, 3.9e-9, 1e-10, '%.2e'),
    'oh_ml60': (1.0e-14, 7.3e-14, 3.5e-14, 1e-15, '%.2e'),
    'so2_ml60': (2.6e-10, 5.0e-9, 1.4e-9, 1e-10, '%.2e'),
    'c5h8_ml60': (1.6e-9, 6.2e-8, 1.5e-8, 1e-9, '%.2e'),
    'ch4_c_ml60': (9.9e-7, 1.02e-6, 1.0e-6, 1e-9, '%.2e'),
    'aermr09_ml60': (1.2e-10, 1.0e-9, 3.1e-10, 1e-11, '%.2e'),
    'aermr04_ml60': (3.7e-10, 4.0e-8, 1.0e-8, 1e-9, '%.2e'),
    'aermr11_ml60': (5.5e-10, 3.0e-9, 1.2e-9, 1e-10, '%.2e'),
    'AOD550_true_CAMS': (0.11, 1.02, 0.40, 0.01, '%.2f'),
    'SZA_deg': (6.0, 36.0, 18.5, 0.5, '%.1f'),
    'latitude': (9.75, 11.25, 10.5, 0.25, '%.2f'),
    'longitude': (6.75, 8.25, 7.5, 0.25, '%.2f'),
}

# ==========================================
# 3. DATA LOADING
# ==========================================
@st.cache_resource
def load_model():
    app_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(app_dir)
    model_path = os.path.join(project_root, 'models', 'xgboost_ope_surrogate.pkl')
    return joblib.load(model_path)

@st.cache_data
def load_model_results():
    app_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(app_dir)
    path = os.path.join(project_root, 'data', 'processed', 'step12_13_model_results.json')
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return {"model_comparison_summary": []}

# ==========================================
# 4. MAIN APP LOGIC
# ==========================================
def main():
    st.title('🌤️ Ozone Production Efficiency (OPE)')
    st.markdown("#### Machine Learning Surrogate Model · Kaduna Region")
    
    st.markdown(
        "This app replaces the full atmospheric box-model kinetic chain "
        "with a fast **XGBoost surrogate model** "
        "(test R² = 0.9834, on a fully held-out 2023–2024 test set). "
        "Set the raw meteorological and atmospheric-composition inputs below "
        "to get an instant prediction."
    )

    tab1, tab2, tab3 = st.tabs(['🔮 Predict OPE', '📊 Model Insights', 'ℹ️ About'])

    model = load_model()

    with tab1:
        st.markdown('### Set Input Conditions')
        
        # Wrapped inputs in a form for a smoother user experience
        with st.form("prediction_form"):
            col1, col2, col3 = st.columns(3)

            groups = {
                '🌤️ Meteorology': ['t_era5_925hPa_K', 'rh_era5_925hPa_pct', 'q_era5_925hPa_kgkg',
                                'u_era5_925hPa_ms', 'v_era5_925hPa_ms', 'w_era5_925hPa_Pas', 'z_era5_925hPa_m2s2'],
                '🧪 Chemical Composition': ['go3_ml60', 'no2_ml60', 'no_ml60', 'co_ml60',
                                                                'hcho_ml60', 'oh_ml60', 'so2_ml60', 'c5h8_ml60',
                                                                'ch4_c_ml60'],
                '🌍 Aerosols & Location': ['aermr09_ml60', 'aermr04_ml60', 'aermr11_ml60',
                                                        'AOD550_true_CAMS', 'SZA_deg', 'latitude', 'longitude']
            }

            inputs = {}
            cols = [col1, col2, col3]
            
            for (group_name, feats), col in zip(groups.items(), cols):
                with col:
                    st.markdown(f'**{group_name}**')
                    for feat in feats:
                        lo, hi, default, step, fmt = RANGES[feat]
                        label = FEATURE_LABELS[feat]
                        
                        inputs[feat] = st.number_input(
                            label, 
                            min_value=float(lo), 
                            max_value=float(hi),
                            value=float(default),
                            step=float(step),
                            format=fmt,
                            key=feat
                        )

            st.markdown("---")
            st.markdown('**📅 Select Month (for seasonal cycle features)**')
            month_names = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
            month = st.radio(
                'Month',
                options=list(range(1, 13)),
                format_func=lambda m: month_names[m-1],
                horizontal=True,
                label_visibility='collapsed',
                key='month_selector'
            )
            inputs['month_sin'] = np.sin(2 * np.pi * month / 12)
            inputs['month_cos'] = np.cos(2 * np.pi * month / 12)

            st.write("")
            submit = st.form_submit_button('Predict OPE', type='primary', use_container_width=True)

        if submit:
            X = pd.DataFrame([inputs])[FEATURE_COLS]
            log_pred = model.predict(X)[0]
            ope_pred = float(np.exp(log_pred))

            st.markdown('---')
            colA, colB = st.columns([1.2, 1])
            
            with colA:
                st.subheader("Prediction Result")
                st.metric('Predicted OPE', f'{ope_pred:.2f}')
                season = 'Harmattan (dry)' if month in [11, 12, 1, 2, 3] else 'Non-Harmattan (wet)'
                st.write(f'**Season:** {season}')
                
                st.markdown("#### Interpretation")
                if ope_pred < 4.0:
                    efficiency_level = "relatively low"
                    context = "Conditions are likely NOx-rich or VOC-limited, where adding more NOx might actually suppress ozone formation."
                elif 4.0 <= ope_pred <= 7.0:
                    efficiency_level = "moderate"
                    context = "This falls right in the middle of the region's atmospheric chemistry conditions."
                else:
                    efficiency_level = "highly efficient"
                    context = "Conditions are likely NOx-limited, meaning that even a small addition of NOx will result in rapid and significant ozone production."

                st.info(
                    f"**What does this mean?**\n\n"
                    f"An OPE of **{ope_pred:.2f}** indicates that for every 1 molecule of NOx consumed, "
                    f"approximately **{ope_pred:.2f} molecules of Ozone (O₃) are produced**.\n\n"
                    f"In the context of the Kaduna region, this is considered **{efficiency_level}**. {context}"
                )

            with colB:
                # Gauge Chart 
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = ope_pred,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "Ozone Production Efficiency<br><span style='font-size:0.8em;color:gray'>mol O₃ / mol NOₓ</span>"},
                    gauge = {
                        'axis': {'range': [0, 12], 'tickwidth': 1, 'tickcolor': "darkblue"},
                        'bar': {'color': "#1e3d59"},
                        'bgcolor': "white",
                        'borderwidth': 0,
                        'steps': [
                            {'range': [0, 4], 'color': "#e8f4f8"},
                            {'range': [4, 7], 'color': "#b1d4e0"},
                            {'range': [7, 12], 'color': "#2e8bc0"}
                        ],
                        'threshold': {'line': {'color': "#ff6b6b", 'width': 5}, 'thickness': 0.75, 'value': ope_pred}
                    }
                ))
                fig.update_layout(height=350, margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader('Model Comparison (Held-out 2023-2024 Test Set)')
        results = load_model_results()
        if 'model_comparison_summary' in results:
            summary = pd.DataFrame(results['model_comparison_summary'])
            st.dataframe(summary.style.format({
                'test_R2': '{:.4f}', 'test_RMSE': '{:.1f}', 'test_MAE': '{:.1f}',
                'test_MAPE_pct': '{:.2f}', 'train_R2': '{:.4f}', 'train_test_R2_gap': '{:.4f}'
            }), use_container_width=True)
            st.markdown(f"**Final deployment model:** `{results.get('final_model_selected_for_deployment', 'XGBoost')}`")
            with st.expander('Selection Justification'):
                st.write(results.get('final_model_selection_justification', 'Selected based on optimal balance of speed and validation metrics.'))

        st.markdown("---")
        
        # ---------------------------------------------------------
        # NEW SECTION: Feature Importance replacing Error Residuals
        # ---------------------------------------------------------
        st.subheader('Top 10 Global Drivers of OPE')
        st.markdown(
            "This chart reveals the internal logic of the XGBoost model by displaying **Feature Importance**. "
            "It highlights which atmospheric variables have the strongest mathematical influence on predicting Ozone Production Efficiency across the entire 10-year dataset."
        )
        
        try:
            # Extract feature importance and map to human readable labels
            importances = model.feature_importances_
            
            feat_imp_df = pd.DataFrame({
                'Feature': FEATURE_COLS,
                'Label': [FEATURE_LABELS.get(f, f) for f in FEATURE_COLS],
                'Importance': importances
            }).sort_values(by='Importance', ascending=False).head(10)
            
            # Reverse order for Plotly (so highest is at the top of the horizontal bar chart)
            plot_labels = feat_imp_df['Label'].tolist()[::-1]
            plot_values = feat_imp_df['Importance'].tolist()[::-1]

            # Build horizontal bar chart
            fig2 = go.Figure(go.Bar(
                x=plot_values,
                y=plot_labels,
                orientation='h',
                marker=dict(
                    color=plot_values,
                    colorscale='Blues',
                    line=dict(color='#1e3d59', width=1)
                )
            ))
            
            fig2.update_layout(
                xaxis_title="Relative Importance (Gain)",
                yaxis_title="",
                height=450,
                margin=dict(l=20, r=20, t=30, b=20),
                template="plotly_white"
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Interactive Explainer Box
            st.markdown("#### 🔬 Understanding the Science")
            st.markdown("Select a variable from the top drivers to understand *why* it influences ozone production:")
            
            # Dropdown populated by the actual top 10 features extracted from the model
            selected_feature = st.selectbox("Select a Driver:", feat_imp_df['Label'].tolist(), label_visibility="collapsed")
            
            # Display explanation
            explanation = DRIVER_EXPLANATIONS.get(
                selected_feature, 
                "No detailed explanation available for this variable."
            )
            st.info(f"**{selected_feature}:** {explanation}")

        except AttributeError:
            st.info("Feature importance extraction is not currently supported by the loaded model format.")

    with tab3:
        st.subheader('About this surrogate model')
        st.markdown("""
        **Data sources:** Copernicus CDS (ERA5 reanalysis) + Copernicus ADS (CAMS EAC4
        composition reanalysis + AOD550), Kaduna region, Nigeria (9.75-11.25N, 6.75-8.25E),
        2015-2024 (120 months, 9 grid cells, 1,080 grid-months total).

        **Target:** Ozone Production Efficiency, OPE = P(O3)/L(NOx), computed from the
        corrected box-model kinetic chain documented in the project's EDA report.

        **Surrogate philosophy:** the model is trained ONLY on raw meteorological and
        chemical-composition inputs (the same inputs the box model itself consumes) --
        never on the box model's own intermediate outputs (number concentrations, rate
        constants, j(NO2), P(O3), L(NOx)) -- so it is a genuine emulator of the full
        kinetic chain, not a model that has simply been shown the answer.

        **Train/test split:** strict temporal split -- trained on 2015-2021, validated
        on 2022, tested on 2023-2024 (fully unseen at training time).
        """)

if __name__ == '__main__':
    main()