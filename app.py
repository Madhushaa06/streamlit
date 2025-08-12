# app.py
# This is the enhanced Streamlit app for the diabetes prediction model.

# Import necessary libraries
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# --- Part 1: Page Configuration ---
st.set_page_config(
    page_title="Interactive Diabetes Prediction",
    page_icon="🩺",
    layout="wide",
)

# --- Part 2: Load Model and Data ---
@st.cache_resource
def load_model_and_scaler():
    """Loads the pre-trained model and scaler."""
    try:
        model = joblib.load('model.pkl')
        scaler = joblib.load('scaler.pkl')
        return model, scaler
    except FileNotFoundError:
        st.error("Model or scaler file not found. Please run the model_training.ipynb notebook first.")
        st.stop()

@st.cache_data
def load_data():
    """Loads and preprocesses the dataset."""
    try:
        df = pd.read_csv('data/diabetes.csv')
        # Impute missing values for demonstration in the app
        cols_to_replace = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
        df[cols_to_replace] = df[cols_to_replace].replace(0, np.nan)
        for col in cols_to_replace:
            df[col].fillna(df.groupby('Outcome')[col].transform('median'), inplace=True)
        return df
    except FileNotFoundError:
        st.error("Dataset file 'diabetes.csv' not found.")
        st.stop()

# Load the model, scaler, and data
model, scaler = load_model_and_scaler()
df = load_data()

# --- Part 3: Streamlit App UI ---
# Sidebar for Navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox("Choose a section", ["📊 Data Exploration", "🔮 Model Prediction", "🔍 What-if Analysis", "📈 Model Performance"])
st.sidebar.markdown("---")
st.sidebar.info("This app predicts diabetes based on user inputs using a pre-trained Random Forest model.")

# --- Part 4: Display Content based on Navigation ---
if page == "📊 Data Exploration":
    st.title("📊 Diabetes Dataset Exploration")
    st.write("This section provides an overview of the dataset used to train the machine learning model.")

    st.subheader("Dataset Overview")
    st.write("First 5 rows of the dataset:")
    st.dataframe(df.head())
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("Dataset Shape:")
        st.code(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    with col2:
        st.write("Column Data Types:")
        st.write(df.dtypes)

    st.subheader("Interactive Visualizations")
    st.write("Select features to visualize their distribution and relationship with the outcome.")
    
    # Visualization 1: Distribution of a selected feature
    feature = st.selectbox("Select a feature to plot its distribution:", df.columns[:-1])
    fig, ax = plt.subplots()
    sns.histplot(data=df, x=feature, hue="Outcome", kde=True, ax=ax)
    ax.set_title(f"Distribution of {feature} by Outcome")
    st.pyplot(fig)
    
    # Visualization 2: Pairplot of selected features
    st.write("---")
    st.write("Pairplot of selected features:")
    selected_features = st.multiselect("Choose up to 3 features for a pairplot:", df.columns[:-1], default=['Glucose', 'BMI', 'Age'])
    if len(selected_features) > 1 and len(selected_features) <= 3:
        fig_pair = sns.pairplot(df[selected_features + ['Outcome']], hue='Outcome')
        st.pyplot(fig_pair)
    elif len(selected_features) > 3:
        st.warning("Please select a maximum of 3 features for the pairplot.")

elif page == "🔮 Model Prediction":
    st.title("🔮 Diabetes Prediction")
    st.write("Enter the patient's details below to get a real-time diabetes prediction.")
    
    # Input widgets for user features
    with st.form("prediction_form"):
        st.header("Patient Data")
        
        col1, col2 = st.columns(2)
        with col1:
            pregnancies = st.slider("Pregnancies", 0, 17, 3)
            glucose = st.slider("Glucose (mg/dL)", 40, 200, 120)
            blood_pressure = st.slider("Blood Pressure (mmHg)", 30, 122, 70)
            skin_thickness = st.slider("Skin Thickness (mm)", 5, 99, 25)
        with col2:
            insulin = st.slider("Insulin (mu/L)", 0, 846, 150)
            bmi = st.slider("BMI", 15.0, 67.1, 32.0)
            diabetes_pedigree = st.slider("Diabetes Pedigree Function", 0.078, 2.42, 0.372)
            age = st.slider("Age (years)", 21, 81, 30)

        submitted = st.form_submit_button("Predict Diabetes")

    if submitted:
        with st.spinner("Predicting..."):
            # Create a dataframe with user input
            input_data = pd.DataFrame([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree, age]],
                                     columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])
            
            # Make a prediction
            scaled_input = scaler.transform(input_data)
            prediction = model.predict(scaled_input)[0]
            prediction_proba = model.predict_proba(scaled_input)[0]
            
            st.markdown("---")
            st.subheader("Prediction Result")
            if prediction == 1:
                st.error("Based on the data, the model predicts that the person **is likely to have diabetes**.")
                st.metric("Confidence Score", f"{prediction_proba[1]:.2f}")
            else:
                st.success("Based on the data, the model predicts that the person **is not likely to have diabetes**.")
                st.metric("Confidence Score", f"{prediction_proba[0]:.2f}")
            
            st.write("Please note that this is a machine learning prediction and not a medical diagnosis.")

elif page == "🔍 What-if Analysis":
    st.title("🔍 'What-if' Scenario Analysis")
    st.write("Explore how changes in a single health metric could affect the diabetes prediction.")
    
    # Initial input widgets for a base case
    st.subheader("Initial Patient Profile (Base Case)")
    col_base1, col_base2 = st.columns(2)
    with col_base1:
        base_glucose = st.slider("Glucose (mg/dL) - Base", 40, 200, 120, key='base_glucose')
        base_bmi = st.slider("BMI - Base", 15.0, 67.1, 32.0, key='base_bmi')
    with col_base2:
        base_age = st.slider("Age (years) - Base", 21, 81, 30, key='base_age')
        base_blood_pressure = st.slider("Blood Pressure (mmHg) - Base", 30, 122, 70, key='base_bp')
    
    # Default values for other features to create a complete input vector
    other_features = [3, 150, 25, 0.372] # Pregnancies, Insulin, SkinThickness, DiabetesPedigreeFunction

    # Create the base input data
    base_input = pd.DataFrame([[other_features[0], base_glucose, base_blood_pressure, other_features[2], 
                               other_features[1], base_bmi, other_features[3], base_age]], 
                              columns=['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'])

    # Predict for the base case
    scaled_base_input = scaler.transform(base_input)
    base_prediction = model.predict(scaled_base_input)[0]
    base_proba = model.predict_proba(scaled_base_input)[0][base_prediction]
    
    st.markdown("---")
    st.subheader("Base Case Prediction")
    if base_prediction == 1:
        st.error(f"Base Prediction: **Diabetic** (Confidence: {base_proba:.2f})")
    else:
        st.success(f"Base Prediction: **Non-Diabetic** (Confidence: {base_proba:.2f})")

    st.markdown("---")
    st.subheader("Modify a Feature to see its Impact")
    
    col_whatif1, col_whatif2 = st.columns(2)
    
    with col_whatif1:
        whatif_feature = st.selectbox("Select a feature to change:", ['Glucose', 'BMI', 'BloodPressure', 'Age'])
        if whatif_feature == 'Glucose':
            whatif_value = st.slider("New Glucose Value", 40, 200, base_glucose)
        elif whatif_feature == 'BMI':
            whatif_value = st.slider("New BMI Value", 15.0, 67.1, base_bmi)
        elif whatif_feature == 'BloodPressure':
            whatif_value = st.slider("New Blood Pressure Value", 30, 122, base_blood_pressure)
        elif whatif_feature == 'Age':
            whatif_value = st.slider("New Age Value", 21, 81, base_age)

    with col_whatif2:
        st.markdown("### What-if Prediction")
        
        # Create a copy of the base input and modify the selected feature
        whatif_input = base_input.copy()
        whatif_input[whatif_feature] = whatif_value
        
        # Predict for the What-if scenario
        scaled_whatif_input = scaler.transform(whatif_input)
        whatif_prediction = model.predict(scaled_whatif_input)[0]
        whatif_proba = model.predict_proba(scaled_whatif_input)[0][whatif_prediction]
        
        if whatif_prediction == 1:
            st.error(f"What-if Prediction: **Diabetic** (Confidence: {whatif_proba:.2f})")
        else:
            st.success(f"What-if Prediction: **Non-Diabetic** (Confidence: {whatif_proba:.2f})")
        
        # Compare base vs. what-if
        if base_prediction != whatif_prediction:
            st.warning(f"The change in {whatif_feature} has **flipped the prediction!** This highlights its importance.")
            
elif page == "📈 Model Performance":
    st.title("📈 Model Performance")
    st.write("Evaluation metrics for the trained model.")

    # Split data to get test set for evaluation
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Make predictions on the test set
    scaled_X_test = scaler.transform(X_test)
    y_pred = model.predict(scaled_X_test)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    st.subheader("Evaluation Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{accuracy:.2f}")
    col2.metric("Precision", f"{precision:.2f}")
    col3.metric("Recall", f"{recall:.2f}")
    col4.metric("F1-Score", f"{f1:.2f}")

    st.subheader("Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Diabetic', 'Diabetic'],
                yticklabels=['Non-Diabetic', 'Diabetic'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)
