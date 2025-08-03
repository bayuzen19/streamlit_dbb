from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import numpy as np
from ml_pipeline import TelcoChurnPipeline

# Initialize FastAPI
app = FastAPI(title="Telco Churn Prediction API", version="1.0.0")

# Load model
pipeline = TelcoChurnPipeline()
try:
    pipeline.load_model()
except:
    print("Model not found. Please train the model first.")

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/")
def read_root():
    return {"message": "Telco Churn Prediction API"}

@app.post("/predict")
def predict_churn(customer: CustomerData):
    try:
        # Convert to DataFrame
        data = pd.DataFrame([customer.dict()])
        
        # Make prediction
        predictions, probabilities = pipeline.predict(data)
        
        # Get class labels
        churn_labels = pipeline.label_encoders['Churn'].classes_
        
        result = {
            "prediction": churn_labels[predictions[0]],
            "probability": {
                churn_labels[0]: float(probabilities[0][0]),
                churn_labels[1]: float(probabilities[0][1])
            },
            "churn_risk": "High" if probabilities[0][1] > 0.7 else "Medium" if probabilities[0][1] > 0.3 else "Low"
        }
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get("/model-info")
def get_model_info():
    try:
        return {
            "model_type": type(pipeline.model).__name__,
            "features": pipeline.feature_columns,
            "classes": pipeline.label_encoders['Churn'].classes_.tolist()
        }
    except:
        return {"error": "Model not loaded"}