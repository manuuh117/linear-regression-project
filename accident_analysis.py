# accident_severity_analysis.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import LabelEncoder, StandardScaler
import pickle
import warnings
warnings.filterwarnings('ignore')
import os

def create_synthetic_data():
    """Create synthetic data if no real dataset is available"""
    print("Creating synthetic accident data for demonstration...")
    np.random.seed(42)
    n_samples = 10000

    data = {
        'weather_condition': np.random.choice(['Clear', 'Rain', 'Snow', 'Fog'], n_samples, p=[0.6, 0.3, 0.05, 0.05]),
        'road_condition': np.random.choice(['Dry', 'Wet', 'Snowy', 'Icy'], n_samples, p=[0.7, 0.2, 0.05, 0.05]),
        'light_condition': np.random.choice(['Daylight', 'Dark', 'Dawn', 'Dusk'], n_samples, p=[0.6, 0.3, 0.05, 0.05]),
        'speed_limit': np.random.randint(20, 80, n_samples),
        'num_vehicles': np.random.randint(1, 5, n_samples),
        'collision_type': np.random.choice(['Rear-end', 'Head-on', 'Side-swipe', 'Angle'], n_samples),
        'urban_rural': np.random.choice(['Urban', 'Rural'], n_samples, p=[0.7, 0.3]),
        'alcohol_involved': np.random.choice([0, 1], n_samples, p=[0.85, 0.15]),
        'time_of_day': np.random.randint(0, 24, n_samples),  # 0-23 hours
        'accident_severity': np.random.randint(1, 6, n_samples)  # 1-5 scale (1=minor, 5=fatal)
    }

    return pd.DataFrame(data)

def load_real_data(file_path):
    """Load real accident data from CSV file"""
    print(f"Loading real data from {file_path}...")
    df = pd.read_csv(file_path)
    return df

def main():
    print("=" * 60)
    print("ROAD ACCIDENT SEVERITY PREDICTION MODEL")
    print("=" * 60)

    # =========================================================================
    # STEP 1: DATA LOADING - CHOOSE ONE OPTION BELOW
    # =========================================================================

    # OPTION 1: Using my own data
    file_path = r"C:\Users\Administrator\Desktop\accident\analysis\dft-road-casualty-statistics.csv"  #  DATA FILE PATH 
    if os.path.exists(file_path):
        df = load_real_data(file_path)
    else:
        print(f"File {file_path} not found. Using synthetic data.")
        df = create_synthetic_data()

    # OPTION 2: Use synthetic data (for demonstration)
    # df = create_synthetic_data()

    print(f"Dataset loaded with {len(df)} records")
    print(f"Dataset columns: {list(df.columns)}")

    # =========================================================================
    # STEP 2: DATA PREPROCESSING
    # =========================================================================
    print("\n" + "="*50)
    print("DATA PREPROCESSING")
    print("="*50)

    # Display basic info about the dataset
    print("\nDataset Overview:")
    print(df.head())

    print("\nDataset Info:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    # Handle missing values if any
    df = df.dropna()

    # Define categorical columns for encoding
    categorical_columns = ['weather_condition', 'road_condition', 'light_condition',
                          'collision_type', 'urban_rural']

    # Encode categorical variables
    label_encoders = {}
    for col in categorical_columns:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col])
            label_encoders[col] = le
            print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # =========================================================================
    # STEP 3: DEFINE VARIABLES FOR MODEL
    # =========================================================================
    print("\n" + "="*50)
    print("MODEL SETUP")
    print("="*50)

    # Dependent variable (target - what we want to predict)
    target_column = 'accident_severity'  # ← MODIFY THIS if your target has different name

    if target_column not in df.columns:
        print(f"Error: Target column '{target_column}' not found in dataset!")
        print(f"Available columns: {list(df.columns)}")
        return

    y = df[target_column]

    # Independent variables (features)
    feature_columns = [
        'weather_condition_encoded', 'road_condition_encoded',
        'light_condition_encoded', 'speed_limit', 'num_vehicles',
        'collision_type_encoded', 'urban_rural_encoded', 'alcohol_involved'
    ]

    # Add time_of_day if it exists
    if 'time_of_day' in df.columns:
        feature_columns.append('time_of_day')

    # Check if all feature columns exist
    missing_features = [col for col in feature_columns if col not in df.columns]
    if missing_features:
        print(f"Warning: Missing features: {missing_features}")
        feature_columns = [col for col in feature_columns if col in df.columns]

    X = df[feature_columns]

    print(f"Dependent variable (target): {target_column}")
    print(f"Independent variables (features): {feature_columns}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target vector shape: {y.shape}")

    # =========================================================================
    # STEP 4: SPLIT DATA AND TRAIN MODEL
    # =========================================================================
    print("\n" + "="*50)
    print("MODEL TRAINING")
    print("="*50)

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")

    # Optional: Feature scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create and train the linear regression model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Make predictions
    y_pred = model.predict(X_test_scaled)

    # Evaluate the model
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Performance Metrics:")
    print(f"Mean Squared Error (MSE): {mse:.4f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"R-squared Score: {r2:.4f}")
    print(f"Root Mean Squared Error (RMSE): {np.sqrt(mse):.4f}")

    # =========================================================================
    # STEP 5: SAVE THE MODEL AND PREPROCESSORS
    # =========================================================================
    print("\n" + "="*50)
    print("SAVING MODEL")
    print("="*50)

    # Create models directory if it doesn't exist
    os.makedirs('models', exist_ok=True)

    # Save the model
    with open('models/accident_severity_model.pkl', 'wb') as file:
        pickle.dump(model, file)

    # Save the scaler
    with open('models/scaler.pkl', 'wb') as file:
        pickle.dump(scaler, file)

    # Save label encoders
    with open('models/label_encoders.pkl', 'wb') as file:
        pickle.dump(label_encoders, file)

    # Save feature columns
    with open('models/feature_columns.pkl', 'wb') as file:
        pickle.dump(feature_columns, file)

    print("Model and preprocessors saved successfully in 'models' directory:")
    print("  - accident_severity_model.pkl")
    print("  - scaler.pkl")
    print("  - label_encoders.pkl")
    print("  - feature_columns.pkl")

    # =========================================================================
    # STEP 6: MAKE PREDICTIONS ON HYPOTHETICAL DATA
    # =========================================================================
    print("\n" + "="*50)
    print("PREDICTION EXAMPLE")
    print("="*50)

    # Load the saved model for prediction
    with open('models/accident_severity_model.pkl', 'rb') as file:
        loaded_model = pickle.load(file)

    with open('models/label_encoders.pkl', 'rb') as file:
        loaded_encoders = pickle.load(file)

    with open('models/scaler.pkl', 'rb') as file:
        loaded_scaler = pickle.load(file)

    with open('models/feature_columns.pkl', 'rb') as file:
        loaded_feature_columns = pickle.load(file)

    # Create hypothetical accident scenario
    hypothetical_accident = {
        'weather_condition': 'Rain',
        'road_condition': 'Wet',
        'light_condition': 'Dark',
        'speed_limit': 60,
        'num_vehicles': 2,
        'collision_type': 'Head-on',
        'urban_rural': 'Rural',
        'alcohol_involved': 1,
        'time_of_day': 20  # 8 PM
    }

    print("Hypothetical Accident Scenario:")
    for key, value in hypothetical_accident.items():
        print(f"  {key}: {value}")

    # Preprocess the hypothetical data
    hypothetical_features = []
    for col in loaded_feature_columns:
        if col.endswith('_encoded'):
            original_col = col.replace('_encoded', '')
            if original_col in hypothetical_accident:
                encoder = loaded_encoders[original_col]
                encoded_value = encoder.transform([hypothetical_accident[original_col]])[0]
                hypothetical_features.append(encoded_value)
        elif col in hypothetical_accident:
            hypothetical_features.append(hypothetical_accident[col])

    # Scale the features
    hypothetical_scaled = loaded_scaler.transform([hypothetical_features])

    # Make prediction
    severity_prediction = loaded_model.predict(hypothetical_scaled)[0]

    # Clip prediction to reasonable range
    severity_prediction = max(1, min(5, severity_prediction))

    severity_levels = {
        1: "Minor (Property damage only)",
        2: "Moderate (Minor injuries)",
        3: "Serious (Moderate injuries)",
        4: "Severe (Serious injuries)",
        5: "Fatal (Fatalities)"
    }

    predicted_level = round(severity_prediction)
    level_description = severity_levels.get(predicted_level, "Unknown")

    print(f"\nPrediction Results:")
    print(f"Raw Prediction Score: {severity_prediction:.2f}")
    print(f"Predicted Severity Level: {predicted_level} - {level_description}")

    # =========================================================================
    # STEP 7: CREATE VISUALIZATIONS
    # =========================================================================
    print("\n" + "="*50)
    print("CREATING VISUALIZATIONS")
    print("="*50)

    # Create visualizations directory
    os.makedirs('visualizations', exist_ok=True)

    plt.figure(figsize=(20, 15))

    # 1. Actual vs Predicted
    plt.subplot(2, 3, 1)
    plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
    plt.plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    plt.xlabel('Actual Severity')
    plt.ylabel('Predicted Severity')
    plt.title('Actual vs Predicted Severity')
    plt.grid(True, alpha=0.3)

    # 2. Feature Importance
    plt.subplot(2, 3, 2)
    feature_importance = pd.DataFrame({
        'feature': [col.replace('_encoded', '') for col in feature_columns],
        'importance': abs(model.coef_)
    }).sort_values('importance', ascending=True)

    plt.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue')
    plt.title('Feature Importance (Coefficient Magnitude)')
    plt.xlabel('Absolute Coefficient Value')
    plt.grid(True, alpha=0.3)

    # 3. Residuals Plot
    plt.subplot(2, 3, 3)
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6, color='green')
    plt.axhline(y=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Predicted Values')
    plt.ylabel('Residuals')
    plt.title('Residual Plot')
    plt.grid(True, alpha=0.3)

    # 4. Severity Distribution
    plt.subplot(2, 3, 4)
    df['accident_severity'].hist(bins=5, alpha=0.7, color='orange', edgecolor='black')
    plt.xlabel('Severity Level')
    plt.ylabel('Frequency')
    plt.title('Accident Severity Distribution')
    plt.grid(True, alpha=0.3)

    # 5. Prediction Error Distribution
    plt.subplot(2, 3, 5)
    errors = y_test - y_pred
    plt.hist(errors, bins=30, alpha=0.7, color='purple', edgecolor='black')
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2)
    plt.xlabel('Prediction Error')
    plt.ylabel('Frequency')
    plt.title('Prediction Error Distribution')
    plt.grid(True, alpha=0.3)

    # 6. Correlation Heatmap
    plt.subplot(2, 3, 6)
    correlation_matrix = df[feature_columns + [target_column]].corr()
    sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                square=True, fmt='.2f', cbar_kws={'shrink': 0.8})
    plt.title('Feature Correlation Heatmap')
    plt.tight_layout()

    # Save the visualization
    plt.savefig('visualizations/accident_analysis_dashboard.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("Visualizations saved in 'visualizations' directory")

    # =========================================================================
    # STEP 8: MODEL BENEFITS EXPLANATION
    # =========================================================================
    print("\n" + "="*50)
    print("MODEL BENEFITS FOR UNDERDEVELOPED COUNTRIES")
    print("="*50)

    benefits = [
        "1. RESOURCE OPTIMIZATION: Helps allocate limited emergency resources efficiently",
        "2. PREVENTIVE PLANNING: Identifies high-risk factors for targeted interventions",
        "3. INFRASTRUCTURE PRIORITIZATION: Guides road safety improvements where most needed",
        "4. COST-EFFECTIVE: Low-cost data-driven approach vs. physical infrastructure",
        "5. POLICY MAKING: Evidence-based insights for traffic regulations",
        "6. EMERGENCY RESPONSE: Predicts severity to optimize ambulance deployment",
        "7. DRIVER EDUCATION: Identifies key risk factors for public awareness campaigns",
        "8. ACCIDENT HOTSPOTS: Pinpoints dangerous locations for focused enforcement"
    ]

    for benefit in benefits:
        print(benefit)

    print(f"\nExample: For our hypothetical scenario:")
    print(f"- Weather: {hypothetical_accident['weather_condition']}")
    print(f"- Road: {hypothetical_accident['road_condition']}")
    print(f"- Location: {hypothetical_accident['urban_rural']}")
    print(f"- Predicted Severity: Level {predicted_level} ({level_description})")
    print(f"→ Suggests need for: Improved lighting, speed controls, and emergency preparedness")

    print("\n" + "="*60)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Check 'models' directory for saved model files")
    print("2. Check 'visualizations' directory for analysis plots")
    print("3. To use with your own data, modify the file path in the code")
    print("4. Upload all files to GitHub for sharing and reproduction")

if __name__ == "__main__":
    main()