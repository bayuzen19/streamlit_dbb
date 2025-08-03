## Project Overview

This project analyzes customer churn patterns in a telecommunications company using machine learning techniques. The goal is to predict which customers are likely to churn and identify key factors that contribute to customer attrition, enabling proactive retention strategies.

### Business Problem

Customer churn is a critical challenge in the telecommunications industry, directly impacting revenue and growth. Acquiring new customers costs 5-7 times more than retaining existing ones, making churn prediction essential for business sustainability.

### Solution

We developed an end-to-end machine learning solution that:
- Predicts customer churn with 84.9% ROC AUC accuracy
- Identifies key churn risk factors
- Provides actionable business recommendations
- Offers real-time prediction capabilities through web interface and API

## Features

### Machine Learning Pipeline
- Comprehensive data preprocessing with feature engineering
- Multiple algorithm comparison (Random Forest, Gradient Boosting, Logistic Regression)
- Automated model selection based on performance metrics
- Cross-validation and robust evaluation methodology

### Interactive Dashboard
- Professional 5-page Streamlit application
- Exploratory Data Analysis with interactive visualizations
- Model performance analytics and feature importance analysis
- Real-time churn prediction interface
- Responsive design with custom CSS styling

### REST API
- FastAPI backend for real-time predictions
- JSON input/output with data validation
- Model metadata and health check endpoints
- Production-ready with proper error handling

### Key Analytics
- Customer demographic analysis
- Service usage pattern identification
- Financial behavior correlation analysis
- Churn risk factor quantification

## Technology Stack

- **Machine Learning**: Python, Scikit-learn, Pandas, NumPy
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Web Framework**: Streamlit, FastAPI
- **API**: Pydantic, Uvicorn
- **Data Processing**: Pandas, Joblib
- **Deployment**: Docker-ready, Cloud-compatible

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Quick Setup

1. Clone the repository
```bash
git clone https://github.com/bayuzenahmad/telco-churn-analysis.git
cd telco-churn-analysis
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Train the machine learning model
```bash
python fix_and_retrain.py
```

4. Start the Streamlit dashboard
```bash
streamlit run app.py
```

5. Optional: Start the API server (in separate terminal)
```bash
python api.py
```

### Dependencies

```
streamlit==1.39.0
fastapi==0.115.0
uvicorn==0.32.0
scikit-learn==1.5.2
pandas==2.2.3
numpy==1.26.4
matplotlib==3.9.2
seaborn==0.13.2
plotly==5.24.1
joblib==1.4.2
pydantic==2.9.2
requests==2.32.3
```

## Usage

### Dashboard Navigation

The Streamlit dashboard contains five main sections:

1. **Profile**: Developer background and professional experience
2. **Project Overview**: Dataset description and feature definitions
3. **Data Analytics**: Comprehensive exploratory data analysis
4. **Model Performance**: Algorithm comparison and evaluation metrics
5. **Prediction**: Interactive customer churn prediction interface

### Making Predictions

#### Through Dashboard
1. Navigate to the Prediction page
2. Fill in customer information across three categories:
   - Demographics (gender, age, family status, tenure)
   - Services (phone, internet, additional services)
   - Billing (contract type, payment method, charges)
3. Click "Predict Churn" to get results
4. Review prediction, probability, and risk level
5. Follow provided recommendations

#### Through API
```bash
curl -X POST "http://localhost:8000/predict" \
-H "Content-Type: application/json" \
-d '{
    "gender": "Female",
    "SeniorCitizen": 1,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 3,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.50,
    "TotalCharges": 286.50
}'
```

## Project Structure

```
telco-churn-analysis/
├── app.py                      # Main Streamlit application
├── ml_pipeline.py              # Machine learning pipeline
├── api.py                      # FastAPI application
├── config.py                   # Configuration settings
├── fix_and_retrain.py          # Model training script
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── raw_churn.csv              # Dataset
├── model.joblib               # Trained model (generated)
├── preprocessor.joblib        # Data preprocessor (generated)
├── encoders.joblib            # Label encoders (generated)
├── evaluation_results.joblib  # Model evaluation (generated)
└── model_scores.joblib        # Model comparison (generated)
```

## Dataset Description

The dataset contains 7,043 customer records with 21 features:

### Demographics
- **customerID**: Unique customer identifier
- **gender**: Customer gender (Male/Female)
- **SeniorCitizen**: Senior citizen status (0: No, 1: Yes)
- **Partner**: Partner status (Yes/No)
- **Dependents**: Dependents status (Yes/No)
- **tenure**: Months with company

### Services
- **PhoneService**: Phone service subscription
- **MultipleLines**: Multiple phone lines
- **InternetService**: Internet service type (DSL/Fiber optic/No)
- **OnlineSecurity**: Online security service
- **OnlineBackup**: Online backup service
- **DeviceProtection**: Device protection service
- **TechSupport**: Technical support service
- **StreamingTV**: TV streaming service
- **StreamingMovies**: Movie streaming service

### Billing
- **Contract**: Contract term (Month-to-month/One year/Two year)
- **PaperlessBilling**: Paperless billing preference
- **PaymentMethod**: Payment method type
- **MonthlyCharges**: Monthly charge amount
- **TotalCharges**: Total charges to date

### Target Variable
- **Churn**: Customer churn status (Yes/No)

## Model Performance

### Best Model: Random Forest
- **ROC AUC Score**: 84.9%
- **Accuracy**: 76.2%
- **Precision**: 65.8%
- **Recall**: 52.1%
- **F1-Score**: 58.0%

### Model Comparison
| Model | CV Score | Test Score | Performance |
|-------|----------|------------|-------------|
| Random Forest | 0.847 ± 0.024 | 0.849 | Best |
| Gradient Boosting | 0.841 ± 0.019 | 0.845 | Good |
| Logistic Regression | 0.832 ± 0.027 | 0.835 | Good |

## API Documentation

### Endpoints

#### Health Check
- **GET** `/`
- Returns API status

#### Model Information
- **GET** `/model-info`
- Returns model metadata and feature list

#### Predict Churn
- **POST** `/predict`
- Predicts customer churn probability

**Request Body:**
```json
{
    "gender": "string",
    "SeniorCitizen": 0,
    "Partner": "string",
    "Dependents": "string",
    "tenure": 0,
    "PhoneService": "string",
    "MultipleLines": "string",
    "InternetService": "string",
    "OnlineSecurity": "string",
    "OnlineBackup": "string",
    "DeviceProtection": "string",
    "TechSupport": "string",
    "StreamingTV": "string",
    "StreamingMovies": "string",
    "Contract": "string",
    "PaperlessBilling": "string",
    "PaymentMethod": "string",
    "MonthlyCharges": 0.0,
    "TotalCharges": 0.0
}
```

**Response:**
```json
{
    "prediction": "Yes",
    "probability": {
        "No": 0.23,
        "Yes": 0.77
    },
    "churn_risk": "High"
}
```

## Deployment

### Local Deployment
1. Follow installation instructions
2. Run `streamlit run app.py` for dashboard
3. Run `python api.py` for API server


## License

This project is licensed under the MIT License. See LICENSE file for details.

## Contact

**Bayuzen Ahmad**
- Email: bayuzen19@gmail.com
- LinkedIn: [linkedin.com/in/bayuzenahmad](https://linkedin.com/in/bayuzenahmad)
- GitHub: [github.com/bayuzenahmad](https://github.com/bayuzenahmad)
- Phone: +62 853 5417 2133
- Location: Jakarta Metropolitan Area, Indonesia