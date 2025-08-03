import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

class TelcoChurnPipeline:
    def __init__(self):
        self.preprocessor = None
        self.model = None
        self.label_encoders = {}
        self.feature_columns = None
        
    def load_data(self, file_path):
        """Load and basic preprocessing of data"""
        df = pd.read_csv(file_path)
        
        # Handle TotalCharges - convert to numeric
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
        
        return df
    
    def preprocess_data(self, df):
        """Preprocess the data"""
        # Create copy
        data = df.copy()
        
        # Drop customerID if it exists
        if 'customerID' in data.columns:
            data = data.drop('customerID', axis=1)
        
        # Create new features
        data['TenureGroup'] = pd.cut(data['tenure'], bins=[0, 12, 24, 48, 72], 
                                   labels=['0-12', '12-24', '24-48', '48+'])
        data['ChargesPerTenure'] = data['TotalCharges'] / (data['tenure'] + 1)
        
        # Encode categorical variables
        categorical_columns = ['gender', 'Partner', 'Dependents', 'PhoneService', 
                             'MultipleLines', 'InternetService', 'OnlineSecurity',
                             'OnlineBackup', 'DeviceProtection', 'TechSupport',
                             'StreamingTV', 'StreamingMovies', 'Contract',
                             'PaperlessBilling', 'PaymentMethod', 'TenureGroup']
        
        for col in categorical_columns:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                data[col] = self.label_encoders[col].fit_transform(data[col].astype(str))
            else:
                data[col] = self.label_encoders[col].transform(data[col].astype(str))
        
        # Encode target
        if 'Churn' in data.columns:
            if 'Churn' not in self.label_encoders:
                self.label_encoders['Churn'] = LabelEncoder()
                data['Churn'] = self.label_encoders['Churn'].fit_transform(data['Churn'])
            else:
                data['Churn'] = self.label_encoders['Churn'].transform(data['Churn'])
        
        return data
    
    def train_models(self, df):
        """Train multiple models and select the best one"""
        # Preprocess data
        data = self.preprocess_data(df)
        
        # Prepare features and target
        X = data.drop('Churn', axis=1)
        y = data['Churn']
        self.feature_columns = X.columns.tolist()
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                          random_state=42, stratify=y)
        
        # Scale features
        self.preprocessor = StandardScaler()
        X_train_scaled = self.preprocessor.fit_transform(X_train)
        X_test_scaled = self.preprocessor.transform(X_test)
        
        # Models to try
        models = {
            'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42),
            'GradientBoosting': GradientBoostingClassifier(random_state=42),
            'LogisticRegression': LogisticRegression(random_state=42)
        }
        
        best_score = 0
        best_model_name = None
        model_scores = {}
        
        print("Training models...")
        for name, model in models.items():
            # Cross validation
            if name == 'LogisticRegression':
                scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
                model.fit(X_train_scaled, y_train)
                y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
            else:
                scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
                model.fit(X_train, y_train)
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            
            test_score = roc_auc_score(y_test, y_pred_proba)
            model_scores[name] = {
                'cv_mean': scores.mean(),
                'cv_std': scores.std(),
                'test_score': test_score,
                'model': model
            }
            
            print(f"{name}: CV Score = {scores.mean():.4f} (+/- {scores.std() * 2:.4f}), Test Score = {test_score:.4f}")
            
            if test_score > best_score:
                best_score = test_score
                best_model_name = name
        
        # Select best model
        self.model = model_scores[best_model_name]['model']
        print(f"\nBest model: {best_model_name} with test score: {best_score:.4f}")
        
        # Store results for later use
        self.model_scores = model_scores
        self.X_test = X_test_scaled if best_model_name == 'LogisticRegression' else X_test
        self.y_test = y_test
        
        return model_scores
    
    def evaluate_model(self):
        """Evaluate the best model"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Predictions
        y_pred = self.model.predict(self.X_test)
        y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
        
        # Classification report
        print("Classification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # ROC AUC
        roc_auc = roc_auc_score(self.y_test, y_pred_proba)
        print(f"ROC AUC Score: {roc_auc:.4f}")
        
        return {
            'classification_report': classification_report(self.y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(self.y_test, y_pred),
            'roc_auc': roc_auc,
            'y_true': self.y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }
    
    def predict(self, data):
        """Make predictions on new data"""
        if self.model is None:
            raise ValueError("Model not trained yet!")
        
        # Preprocess data
        processed_data = self.preprocess_data(data)
        
        # Ensure same columns as training
        for col in self.feature_columns:
            if col not in processed_data.columns:
                processed_data[col] = 0
        
        processed_data = processed_data[self.feature_columns]
        
        # Scale if needed
        if hasattr(self.model, 'coef_'):  # LogisticRegression
            processed_data = self.preprocessor.transform(processed_data)
        
        # Predict
        predictions = self.model.predict(processed_data)
        probabilities = self.model.predict_proba(processed_data)
        
        return predictions, probabilities
    
    def save_model(self, model_path='model.joblib', preprocessor_path='preprocessor.joblib', 
                   encoders_path='encoders.joblib'):
        """Save trained model and preprocessors"""
        joblib.dump(self.model, model_path)
        joblib.dump(self.preprocessor, preprocessor_path)
        joblib.dump(self.label_encoders, encoders_path)
        joblib.dump(self.feature_columns, 'feature_columns.joblib')
        print(f"Model saved to {model_path}")
    
    def load_model(self, model_path='model.joblib', preprocessor_path='preprocessor.joblib',
                   encoders_path='encoders.joblib'):
        """Load trained model and preprocessors"""
        self.model = joblib.load(model_path)
        self.preprocessor = joblib.load(preprocessor_path)
        self.label_encoders = joblib.load(encoders_path)
        self.feature_columns = joblib.load('feature_columns.joblib')
        print(f"Model loaded from {model_path}")

def main():
    """Main training function"""
    # Initialize pipeline
    pipeline = TelcoChurnPipeline()
    
    # Load data
    df = pipeline.load_data('./data/raw_churn.csv')
    print(f"Data loaded: {df.shape}")
    
    # Train models
    model_scores = pipeline.train_models(df)
    
    # Evaluate best model
    evaluation = pipeline.evaluate_model()
    
    # Save model
    pipeline.save_model()
    
    print("\nTraining completed!")
    return pipeline, evaluation

if __name__ == "__main__":
    pipeline, evaluation = main()