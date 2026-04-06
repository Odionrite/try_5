import streamlit as st
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

# --- 1. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="Wrexham Solar Yield Predictor",
    page_icon="☀️",
    layout="wide"
)

# Custom CSS for a professional "Postgraduate Research" look
st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stMetric { background-color: #ffffff; padding: 20px; border-radius: 12px; box-shadow: 0 4px 6px rgba(0,0,0,0.05); border: 1px solid #eef2f6; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3.5em; background-color: #28a745; color: white; font-weight: bold; border: none; }
    .stButton>button:hover { background-color: #218838; border: none; }
    </style>
    """, unsafe_allow_html=True)

# --- 2. ROBUST ASSET LOADING ---
@st.cache_resource
def load_production_assets():
    try:
        # Loading the artifacts exactly as named in your diagnostic
        model = joblib.load('wrexham_solar_model.pkl')
        scaler = joblib.load('wrexham_solar_scaler.pkl')
        # We derive the "Truth" from the scaler to prevent 'Unseen Feature' errors
        expected_features = list(scaler.feature_names_in_)
        return model, scaler, expected_features
    except Exception as e:
        st.error(f"❌ Critical Error Loading Model Artifacts: {e}")
        return None, None, None

model, scaler, feature_names = load_production_assets()

# --- 3. SIDEBAR: ENVIRONMENTAL INPUTS ---
with st.sidebar:
    st.header("📍 Parameter Control")
    st.markdown("Adjust the environment variables to simulate Wrexham solar conditions.")
    
    # Date & Time Inputs
    selected_date = st.date_input("Select Date", datetime(2026, 6, 21)) # Default to Summer Solstice
    selected_time = st.time_input("Select Time", datetime.strptime("12:00", "%H:%M").time())
    
    st.divider()
    
    # Physical Inputs
    temp = st.slider("Ambient Temperature (°C)", -10.0, 40.0, 20.0, step=0.5)
    irradiance = st.slider("Solar Irradiance (W/m²)", 0, 1200, 800, step=10)
    
    st.divider()
    
    # Infrastructure Input
    system_size = st.number_input("PV System Capacity (kWp)", min_value=1.0, max_value=500.0, value=5.0, step=0.5)
    
    predict_btn = st.button("Analyze Solar Potential")

# --- 4. MAIN INTERFACE ---
st.title("☀️ Wrexham Solar Yield Predictor")
st.markdown("#### Postgraduate Machine Learning Task: Development and Deployment of a Model")
st.info(f"**Status:** Model Ready | **Engine:** XGBoost Champion | **Target Array:** {system_size}kWp Monocrystalline")

if model is not None:
    # Initial state or button trigger
    if predict_btn:
        # --- 5. DYNAMIC FEATURE ENGINEERING ---
        # Time-based cyclicity
        hour_val = selected_time.hour + selected_time.minute/60
        month_val = selected_date.month
        
        # Physics-based Interaction (The 'Super-Feature')
        interaction_val = float(temp) * float(irradiance)
        
        # Create the full data map
        data_map = {
            'Irradiance': float(irradiance),
            'Temp_C': float(temp),
            'hour_sin': np.sin(2 * np.pi * hour_val / 24),
            'hour_cos': np.cos(2 * np.pi * hour_val / 24),
            'month_sin': np.sin(2 * np.pi * month_val / 12),
            'month_cos': np.cos(2 * np.pi * month_val / 12),
            'temp_irradiance_interaction': interaction_val
        }
        
        # Convert to DataFrame and FORCE ALIGNMENT with training schema
        input_df = pd.DataFrame([data_map])
        
        try:
            # Reorder columns to match the scaler's 'fit' order exactly
            input_df = input_df[feature_names]
            
            # --- 6. INFERENCE PIPELINE ---
            scaled_input = scaler.transform(input_df)
            prediction_idx = model.predict(scaled_input)[0]
            
            # --- 7. DYNAMIC RESULTS DISPLAY ---
            st.subheader("Analysis Results")
            
            # Class Mapping
            yield_labels = {0: "Low", 1: "Medium", 2: "High"}
            yield_cat = yield_labels.get(prediction_idx, "Unknown")
            
            # Power Calculation (Based on 5kWp baseline mentioned in research)
            # High ~ 85% efficiency, Med ~ 50%, Low ~ 15%
            base_yield_map = {"High": 4.25, "Medium": 2.50, "Low": 0.75}
            base_kw = base_yield_map.get(yield_cat, 0.0)
            
            # Scaling for the user's specific system size
            final_output_kw = base_kw * (system_size / 5.0)
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Yield Category", yield_cat)
            
            with col2:
                st.metric("Est. Power Output", f"{final_output_kw:.2f} kW")
                
            with col3:
                # Calculate simple efficiency percentage
                efficiency = (final_output_kw / system_size) * 100
                st.metric("System Efficiency", f"{efficiency:.1f}%")
            
            # Feature Transparency (Great for your Master's Report)
            with st.expander("View Model Input Stream"):
                st.write("The following 7 features were fed to the XGBoost 'Brain':")
                st.dataframe(input_df)
                st.caption(f"Input Features Verified: {len(feature_names)}")

        except Exception as e:
            st.error(f"Prediction Pipeline Error: {e}")
            st.info("Check if your model was trained with the exact column names: Irradiance, Temp_C, etc.")
    else:
        st.write("⬅️ Adjust the environmental inputs and click **Analyze Solar Potential** to begin.")

else:
    st.error("Application halted. Artifacts (Pickle files) could not be verified.")

# --- 8. FOOTER ---
st.divider()
st.markdown(f"""
    <div style="text-align: center; color: gray; font-size: 0.8em;">
        Wrexham University - MSc Data Science & Big Data Analytics<br>
        Researcher: <b>Odion Paul Ogiemudia</b> | {datetime.now().strftime('%Y')} Project Deployment
    </div>
    """, unsafe_allow_html=True)