import streamlit as st
import pandas as pd
import numpy as np
from config import DATA_FILE

@st.cache_data
def load_data():
    """Load and preprocess the telco churn dataset"""
    try:
        df = pd.read_csv(DATA_FILE)
        # Handle TotalCharges
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        return df
    except FileNotFoundError:
        st.error(f"Could not find {DATA_FILE}. Please ensure the file exists.")
        return None
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        return None

def get_dataset_summary(df):
    """Get basic summary statistics of the dataset"""
    if df is None:
        return None
    
    summary = {
        'total_customers': len(df),
        'total_features': len(df.columns),
        'churn_rate': (df['Churn'] == 'Yes').mean() * 100,
        'avg_tenure': df['tenure'].mean(),
        'avg_monthly_charges': df['MonthlyCharges'].mean(),
        'avg_total_charges': df['TotalCharges'].mean()
    }
    
    return summary

def prepare_numerical_data(df):
    """Prepare numerical data for correlation analysis"""
    numerical_df = df.copy()
    
    # Encode categorical variables for correlation
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if col != 'customerID':
            numerical_df[col] = pd.Categorical(numerical_df[col]).codes
    
    return numerical_df.drop('customerID', axis=1, errors='ignore')