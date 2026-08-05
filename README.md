# 🌾 Smart Irrigation Need Prediction System

An end-to-end Machine Learning solution that predicts crop **Irrigation Need** (`Low`, `Medium`, `High`) based on soil properties, weather conditions, crop growth stages, and field parameters. Includes a Jupyter notebook training pipeline (`train_model.ipynb`), model serialization (`irrigation_model.pkl`), and an interactive Streamlit web application (`app.py`).

---

## 🌟 Key Features

- **Jupyter Notebook Training Pipeline (`train_model.ipynb`)**:
  - Comprehensive exploratory data analysis on `irrigation_prediction.csv` (10,000 records).
  - Preprocessing pipeline using `ColumnTransformer` with `StandardScaler` (numerical features) and `OneHotEncoder` (categorical features).
  - `RandomForestClassifier` with balanced class weights to address target imbalance.
  - Performance evaluation (Classification Report, Accuracy, Confusion Matrix).
- **Interactive Streamlit Web Application (`app.py`)**:
  - **Custom Emerald Dark Theme**: Agricultural UI with responsive metric cards, probability gauges, and status badges.
  - **Quick Preset Scenarios**: Load preset field scenarios ("High Drought Alert", "Optimal Rainy Field", "Standard Vegetative Maize").
  - **Real-Time Prediction**: Instant prediction badge with confidence probabilities.
  - **Agricultural Action Plan**: Target water depth (mm), total volume (Liters), watering schedules, mulching advice, and soil pH/salinity warnings.
  - **Analytics & Model Insights**: Plotly charts for Feature Importance and Confusion Matrix.
  - **Batch Inference**: Upload custom CSVs for bulk irrigation predictions.

---

## 📁 Repository Structure

```text
irrigation/
│-- irrigation_prediction.csv    # Dataset (10,000 samples, 20 features)
│-- train_model.ipynb            # Jupyter Notebook for EDA & model training
│-- train.py                     # Standalone Python model training script
│-- app.py                       # Interactive Streamlit Web Application
│-- requirements.txt             # Project Python dependencies
│-- irrigation_model.pkl         # Trained model artifact bundle (generated)
└── README.md                    # Project documentation
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
Open terminal/powershell in this project directory and run:

```bash
pip install -r requirements.txt
```

---

### 2. Train Model (Jupyter Notebook or Python Script)

#### Option A: Run standalone Python script
```bash
python train.py
```
*This generates `irrigation_model.pkl`.*

#### Option B: Launch Jupyter Notebook
```bash
jupyter notebook train_model.ipynb
```
*Open and execute all cells in `train_model.ipynb` to inspect training steps and produce `irrigation_model.pkl`.*

---

### 3. Launch Streamlit Web App

Run the following command to start the web app:

```bash
streamlit run app.py
```

The Streamlit web interface will automatically open in your browser at `http://localhost:8501`.

---

## 📊 Dataset Features & Target

- **Target Variable**: `Irrigation_Need` (`Low`, `Medium`, `High`)
- **Numerical Features**: `Soil_pH`, `Soil_Moisture`, `Organic_Carbon`, `Electrical_Conductivity`, `Temperature_C`, `Humidity`, `Rainfall_mm`, `Sunlight_Hours`, `Wind_Speed_kmh`, `Field_Area_hectare`, `Previous_Irrigation_mm`.
- **Categorical Features**: `Soil_Type`, `Crop_Type`, `Crop_Growth_Stage`, `Season`, `Irrigation_Type`, `Water_Source`, `Mulching_Used`, `Region`.

---

## 🛠️ Built With

- **Python 3.10+**
- **Scikit-Learn** (ML Pipeline & Random Forest)
- **Streamlit** (Web Application Framework)
- **Pandas & NumPy** (Data Processing)
- **Plotly** (Interactive Data Visualizations)
- **Joblib** (Model Serialization)
