"""
Irrigation Need Prediction - Model Training Script
Trains a machine learning classifier on irrigation_prediction.csv and exports the pipeline model.
"""

import pandas as pd
import numpy as np
import joblib
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

def train_irrigation_model():
    print("Loading dataset...")
    df = pd.read_csv('irrigation_prediction.csv')
    
    target_col = 'Irrigation_Need'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    categorical_cols = X.select_dtypes(include=['object', 'string']).columns.tolist()
    numerical_cols = X.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Numerical columns ({len(numerical_cols)}): {numerical_cols}")
    print(f"Categorical columns ({len(categorical_cols)}): {categorical_cols}")
    
    # Store dynamic metadata for Streamlit UI bounds & options
    cat_options = {col: df[col].unique().tolist() for col in categorical_cols}
    num_stats = {col: {
        'min': float(df[col].min()),
        'max': float(df[col].max()),
        'mean': float(df[col].mean()),
        'median': float(df[col].median())
    } for col in numerical_cols}
    
    # Define preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )
    
    # Model definition with balanced class weights for dataset imbalance (High vs Medium vs Low)
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        random_state=42,
        class_weight='balanced',
        n_jobs=-1
    )
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', clf)
    ])
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print("Training Random Forest Classifier...")
    pipeline.fit(X_train, y_train)
    
    # Predictions & evaluation
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=['Low', 'Medium', 'High'])
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {acc:.4f}")
    print("\nClassification Report:\n", report)
    
    # Extract Feature Importances
    ohe_cat_features = pipeline.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols)
    all_feature_names = numerical_cols + list(ohe_cat_features)
    importances = pipeline.named_steps['classifier'].feature_importances_
    
    feature_imp_df = pd.DataFrame({
        'feature': all_feature_names,
        'importance': importances
    }).sort_values(by='importance', ascending=False)
    
    # Package artifact bundle
    artifact = {
        'pipeline': pipeline,
        'numerical_cols': numerical_cols,
        'categorical_cols': categorical_cols,
        'cat_options': cat_options,
        'num_stats': num_stats,
        'target_classes': ['Low', 'Medium', 'High'],
        'accuracy': float(acc),
        'classification_report_str': report,
        'confusion_matrix': cm.tolist(),
        'feature_importance': feature_imp_df.head(20).to_dict(orient='records'),
        'trained_at': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }
    
    model_filename = 'irrigation_model.pkl'
    joblib.dump(artifact, model_filename)
    print(f"Successfully exported model artifact to '{model_filename}'!")

if __name__ == '__main__':
    train_irrigation_model()
