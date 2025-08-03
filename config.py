"""Configuration file for the application"""

# API Configuration
API_BASE_URL = "http://localhost:8000"

# File paths
DATA_FILE = "./data/raw_churn.csv"
MODEL_PATH = "model.joblib"
PREPROCESSOR_PATH = "preprocessor.joblib"
ENCODERS_PATH = "encoders.joblib"

# UI Configuration
MAIN_HEADER_COLOR = "#667eea"
SECTION_HEADER_COLOR = "#2E86C1"
SUCCESS_COLOR = "#27AE60"
ERROR_COLOR = "#E74C3C"
WARNING_COLOR = "#F39C12"

# Chart colors
CHART_COLORS = {
    'primary': '#2E86C1',
    'secondary': '#E74C3C',
    'success': '#27AE60',
    'warning': '#F39C12',
    'info': '#17A2B8'
}

# Feature definitions
FEATURE_DEFINITIONS = {
    "customerID": "Unique identifier for each customer",
    "gender": "Customer gender (Male/Female)",
    "SeniorCitizen": "Whether customer is senior citizen (0: No, 1: Yes)",
    "Partner": "Whether customer has a partner (Yes/No)",
    "Dependents": "Whether customer has dependents (Yes/No)",
    "tenure": "Number of months customer has stayed with company",
    "PhoneService": "Whether customer has phone service (Yes/No)",
    "MultipleLines": "Whether customer has multiple lines (Yes/No/No phone service)",
    "InternetService": "Type of internet service (DSL/Fiber optic/No)",
    "OnlineSecurity": "Whether customer has online security (Yes/No/No internet service)",
    "OnlineBackup": "Whether customer has online backup (Yes/No/No internet service)",
    "DeviceProtection": "Whether customer has device protection (Yes/No/No internet service)",
    "TechSupport": "Whether customer has tech support (Yes/No/No internet service)",
    "StreamingTV": "Whether customer has streaming TV (Yes/No/No internet service)",
    "StreamingMovies": "Whether customer has streaming movies (Yes/No/No internet service)",
    "Contract": "Contract term (Month-to-month/One year/Two year)",
    "PaperlessBilling": "Whether customer has paperless billing (Yes/No)",
    "PaymentMethod": "Payment method (Electronic check/Mailed check/Bank transfer/Credit card)",
    "MonthlyCharges": "Monthly charge amount",
    "TotalCharges": "Total amount charged to customer",
    "Churn": "Whether customer churned (Yes/No) - TARGET VARIABLE"
}