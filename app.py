import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Clean Streamlit Setup
st.set_page_config(
    page_title="Smart Irrigation Predictor",
    page_icon="🌱",
    layout="centered"
)

# Load Model Pipeline
MODEL_FILE = 'irrigation_model.pkl'

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_FILE):
        import subprocess
        subprocess.run(["python", "train.py"], check=True)
    return joblib.load(MODEL_FILE)

try:
    artifact = load_model()
    pipeline = artifact['pipeline']
    cat_options = artifact['cat_options']
    num_stats = artifact['num_stats']
except Exception as e:
    st.error(f"Error loading model artifact: {str(e)}")
    st.stop()

# Header
st.title("🌱 Smart Irrigation Predictor")
st.write("Accurately predict crop **Irrigation Need** (`Low`, `Medium`, `High`) based on soil, crop, and weather conditions.")

st.divider()

# Quick Scenario Selector for Instant Testing
preset = st.selectbox(
    "⚡ Quick Preset Scenarios (Test Real Field Cases)",
    ["Custom Inputs", "🚨 High Need (Dry Soil & Heatwave)", "⚠️ Medium Need (Flowering Crop)", "✅ Low Need (Rainy & Moist Soil)"]
)

# Set defaults based on selected preset
if preset == "🚨 High Need (Dry Soil & Heatwave)":
    def_moisture, def_temp, def_humidity, def_rainfall = 11.5, 41.0, 28.0, 300.0
    def_soil, def_crop, def_stage, def_mulch = "Sandy", "Cotton", "Flowering", "No"
elif preset == "⚠️ Medium Need (Flowering Crop)":
    def_moisture, def_temp, def_humidity, def_rainfall = 24.5, 32.0, 52.0, 950.0
    def_soil, def_crop, def_stage, def_mulch = "Loamy", "Maize", "Flowering", "No"
elif preset == "✅ Low Need (Rainy & Moist Soil)":
    def_moisture, def_temp, def_humidity, def_rainfall = 55.0, 22.0, 85.0, 2100.0
    def_soil, def_crop, def_stage, def_mulch = "Clay", "Rice", "Vegetative", "Yes"
else:
    def_moisture, def_temp, def_humidity, def_rainfall = 28.0, 30.0, 55.0, 1000.0
    def_soil, def_crop, def_stage, def_mulch = cat_options['Soil_Type'][0], cat_options['Crop_Type'][0], cat_options['Crop_Growth_Stage'][0], "No"

st.subheader("📋 Input Field & Weather Conditions")

col1, col2 = st.columns(2)

with col1:
    soil_moisture = st.slider("Soil Moisture (%)", 5.0, 75.0, float(def_moisture), 0.5)
    temp_c = st.slider("Temperature (°C)", 10.0, 48.0, float(def_temp), 0.5)
    humidity = st.slider("Humidity (%)", 15.0, 95.0, float(def_humidity), 1.0)
    soil_type = st.selectbox("Soil Type", cat_options['Soil_Type'], index=cat_options['Soil_Type'].index(def_soil) if def_soil in cat_options['Soil_Type'] else 0)
    crop_type = st.selectbox("Crop Type", cat_options['Crop_Type'], index=cat_options['Crop_Type'].index(def_crop) if def_crop in cat_options['Crop_Type'] else 0)

with col2:
    rainfall_mm = st.slider("Annual Rainfall (mm)", 100.0, 3000.0, float(def_rainfall), 25.0)
    growth_stage = st.selectbox("Crop Growth Stage", cat_options['Crop_Growth_Stage'], index=cat_options['Crop_Growth_Stage'].index(def_stage) if def_stage in cat_options['Crop_Growth_Stage'] else 0)
    mulching = st.radio("Mulching Used?", ["No", "Yes"], index=0 if def_mulch == "No" else 1, horizontal=True)
    soil_ph = st.slider("Soil pH", 4.0, 9.0, 6.5, 0.1)
    season = st.selectbox("Season", cat_options['Season'])

# Secondary features with balanced medians
input_df = pd.DataFrame([{
    'Soil_Type': soil_type,
    'Soil_pH': soil_ph,
    'Soil_Moisture': soil_moisture,
    'Organic_Carbon': float(num_stats['Organic_Carbon']['median']),
    'Electrical_Conductivity': float(num_stats['Electrical_Conductivity']['median']),
    'Temperature_C': temp_c,
    'Humidity': humidity,
    'Rainfall_mm': rainfall_mm,
    'Sunlight_Hours': float(num_stats['Sunlight_Hours']['median']),
    'Wind_Speed_kmh': float(num_stats['Wind_Speed_kmh']['median']),
    'Crop_Type': crop_type,
    'Crop_Growth_Stage': growth_stage,
    'Season': season,
    'Irrigation_Type': cat_options['Irrigation_Type'][0],
    'Water_Source': cat_options['Water_Source'][0],
    'Field_Area_hectare': float(num_stats['Field_Area_hectare']['median']),
    'Mulching_Used': mulching,
    'Previous_Irrigation_mm': float(num_stats['Previous_Irrigation_mm']['median']),
    'Region': cat_options['Region'][0]
}])

st.divider()

# Predict Action
if st.button("🔮 Predict Irrigation Need", type="primary", use_container_width=True):
    pred = pipeline.predict(input_df)[0]
    probs = pipeline.predict_proba(input_df)[0]
    classes = pipeline.named_steps['classifier'].classes_
    prob_dict = dict(zip(classes, probs))
    confidence = prob_dict.get(pred, 0.0) * 100

    st.subheader("🎯 Prediction Result")

    if pred == 'High':
        st.error(f"🚨 **HIGH IRRIGATION NEED** (Confidence: {confidence:.1f}%)")
        st.info("💧 **Action Plan**: High soil moisture deficit. Apply immediate irrigation (~25-35 mm) to avoid crop stress.")
    elif pred == 'Medium':
        st.warning(f"⚠️ **MEDIUM IRRIGATION NEED** (Confidence: {confidence:.1f}%)")
        st.info("💧 **Action Plan**: Moderate requirement. Schedule light irrigation within 24–48 hours.")
    else:
        st.success(f"✅ **LOW IRRIGATION NEED** (Confidence: {confidence:.1f}%)")
        st.info("🌱 **Action Plan**: Soil moisture level is optimal. No immediate watering required.")

    # Probability Breakdown
    st.write("##### 📊 Prediction Probabilities:")
    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        st.write(f"**Low Need**: `{prob_dict.get('Low', 0.0)*100:.1f}%`")
        st.progress(float(prob_dict.get('Low', 0.0)))
    with col_p2:
        st.write(f"**Medium Need**: `{prob_dict.get('Medium', 0.0)*100:.1f}%`")
        st.progress(float(prob_dict.get('Medium', 0.0)))
    with col_p3:
        st.write(f"**High Need**: `{prob_dict.get('High', 0.0)*100:.1f}%`")
        st.progress(float(prob_dict.get('High', 0.0)))
