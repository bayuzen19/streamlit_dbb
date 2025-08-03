import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from ml_pipeline import TelcoChurnPipeline
from utils.styling import create_main_header, create_section_header, create_metric_card
from config import API_BASE_URL, CHART_COLORS

def show():
    """Display the prediction page"""
    st.markdown(create_main_header("Customer Churn Prediction"), unsafe_allow_html=True)
    
    st.markdown(create_section_header("Enter Customer Information"), unsafe_allow_html=True)
    
    # Input form
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        
        # Demographics
        with col1:
            st.subheader("👤 Demographics")
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x else "No")
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=100, value=12)
        
        # Services
        with col2:
            st.subheader("📞 Services")
            phone_service = st.selectbox("Phone Service", ["No", "Yes"])
            multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
        
        # Billing
        with col3:
            st.subheader("💰 Billing")
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
            payment_method = st.selectbox("Payment Method", 
                                        ["Electronic check", "Mailed check", 
                                         "Bank transfer (automatic)", "Credit card (automatic)"])
            monthly_charges = st.number_input("Monthly Charges", min_value=0.0, max_value=200.0, value=50.0)
            total_charges = st.number_input("Total Charges", min_value=0.0, max_value=10000.0, value=500.0)
        
        submitted = st.form_submit_button("🔮 Predict Churn", use_container_width=True)
    
    if submitted:
        # Prepare data for prediction
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges
        }
        
        # Make prediction
        result = make_prediction(customer_data)
        
        if result:
            show_prediction_results(result, customer_data)

def make_prediction(customer_data):
    """Make prediction using API or local model"""
    # Try API first
    try:
        response = requests.post(f"{API_BASE_URL}/predict", json=customer_data, timeout=5)
        if response.status_code == 200:
            return response.json()
        else:
            st.warning(f"API returned status code: {response.status_code}")
    except requests.exceptions.RequestException:
        st.info("API not available, using local model...")
    
    # Fallback to local prediction
    try:
        pipeline = TelcoChurnPipeline()
        pipeline.load_model()
        df_input = pd.DataFrame([customer_data])
        predictions, probabilities = pipeline.predict(df_input)
        churn_labels = pipeline.label_encoders['Churn'].classes_
        
        prediction = churn_labels[predictions[0]]
        probability = {
            churn_labels[0]: float(probabilities[0][0]),
            churn_labels[1]: float(probabilities[0][1])
        }
        prob_churn = probability.get('Yes', probability.get('1', 0))
        risk_level = "High" if prob_churn > 0.7 else "Medium" if prob_churn > 0.3 else "Low"
        
        return {
            "prediction": prediction,
            "probability": probability,
            "churn_risk": risk_level
        }
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        return None

def show_prediction_results(result, customer_data):
    """Display prediction results"""
    prediction = result["prediction"]
    probability = result["probability"]
    risk_level = result["churn_risk"]
    
    st.markdown(create_section_header("Prediction Results"), unsafe_allow_html=True)
    
    # Main results
    col1, col2, col3 = st.columns(3)
    
    with col1:
        churn_status = "Will Churn" if prediction == "Yes" else "Will Stay"
        color = "error" if prediction == "Yes" else "success"
        st.markdown(create_metric_card(churn_status, "Prediction", color), unsafe_allow_html=True)
    
    with col2:
        churn_prob = probability.get('Yes', probability.get('1', 0)) * 100
        st.markdown(create_metric_card(f"{churn_prob:.1f}%", "Churn Probability"), unsafe_allow_html=True)
    
    with col3:
        color = "error" if risk_level == "High" else "warning" if risk_level == "Medium" else "success"
        st.markdown(create_metric_card(risk_level, "Risk Level", color), unsafe_allow_html=True)
    
    # Probability Chart
    st.subheader("📊 Churn Probability Breakdown")
    prob_df = pd.DataFrame({
        'Outcome': ['Stay', 'Churn'],
        'Probability': [probability.get('No', probability.get('0', 0)), 
                      probability.get('Yes', probability.get('1', 0))]
    })
    
    fig = px.bar(prob_df, x='Outcome', y='Probability', 
                title='Churn Probability Distribution',
                color='Outcome',
                color_discrete_map={'Stay': CHART_COLORS['success'], 'Churn': CHART_COLORS['secondary']})
    fig.update_layout(showlegend=False, yaxis=dict(range=[0, 1]))
    st.plotly_chart(fig, use_container_width=True)
    
    # Customer Profile Summary
    st.markdown(create_section_header("Customer Profile Summary"), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📋 Key Information")
        st.write(f"**Contract Type**: {customer_data['Contract']}")
        st.write(f"**Internet Service**: {customer_data['InternetService']}")
        st.write(f"**Payment Method**: {customer_data['PaymentMethod']}")
        st.write(f"**Tenure**: {customer_data['tenure']} months")
        st.write(f"**Monthly Charges**: ${customer_data['MonthlyCharges']:.2f}")
    
    with col2:
        st.markdown("### 👥 Demographics")
        st.write(f"**Gender**: {customer_data['gender']}")
        st.write(f"**Senior Citizen**: {'Yes' if customer_data['SeniorCitizen'] else 'No'}")
        st.write(f"**Partner**: {customer_data['Partner']}")
        st.write(f"**Dependents**: {customer_data['Dependents']}")
    
    # Recommendations
    show_recommendations(prediction, customer_data, risk_level)

def show_recommendations(prediction, customer_data, risk_level):
    """Show recommendations based on prediction"""
    st.markdown(create_section_header("💡 Recommendations"), unsafe_allow_html=True)
    
    if prediction == "Yes" or risk_level == "High":
        st.markdown("### 🚨 High Priority Actions")
        recommendations = [
            "🎯 **Immediate Intervention Required**: Customer shows high churn risk",
            "📞 **Personal Outreach**: Schedule a call within 48 hours to understand concerns",
            "💰 **Retention Offers**: Consider 10-20% discount or service upgrade",
            "📋 **Service Review**: Conduct comprehensive service satisfaction survey",
            "🤝 **Contract Incentive**: Offer significant benefits for longer-term commitment",
            "🎁 **Value-Added Services**: Provide complimentary premium features for 3 months"
        ]
        
        # Specific recommendations based on profile
        if customer_data['Contract'] == 'Month-to-month':
            recommendations.append("📅 **Contract Upgrade**: Strong incentive for annual contract (e.g., 2 months free)")
        
        if customer_data['PaymentMethod'] == 'Electronic check':
            recommendations.append("💳 **Payment Method**: Incentivize automatic payment methods with discounts")
        
        if customer_data['tenure'] < 12:
            recommendations.append("🎓 **Onboarding Enhancement**: Implement new customer success program")
            
    elif risk_level == "Medium":
        st.markdown("### ⚠️ Moderate Priority Actions")
        recommendations = [
            "📊 **Monitor Closely**: Add to watch list for monthly check-ins",
            "🎁 **Proactive Engagement**: Send satisfaction survey and usage tips",
            "📈 **Upsell Opportunity**: Offer relevant additional services",
            "🔄 **Service Optimization**: Review current plan for better value options",
            "📞 **Quarterly Outreach**: Schedule regular satisfaction calls"
        ]
    else:
        st.markdown("### ✅ Maintenance Actions")
        recommendations = [
            "😊 **Maintain Satisfaction**: Continue providing excellent service",
            "📈 **Growth Opportunity**: Consider offering premium service upgrades",
            "🌟 **Loyalty Program**: Enroll in customer loyalty rewards",
            "🔄 **Regular Check-ins**: Bi-annual satisfaction surveys",
            "📣 **Referral Program**: Encourage customer referrals with incentives"
        ]
    
    for rec in recommendations:
        st.write(rec)
    
    # ROI Calculator
    if prediction == "Yes":
        st.markdown("### 💵 Retention ROI Calculator")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            retention_cost = st.number_input("Retention Cost ($)", value=100, min_value=0)
        
        with col2:
            monthly_revenue = customer_data['MonthlyCharges']
            st.metric("Monthly Revenue", f"${monthly_revenue:.2f}")
        
        with col3:
            estimated_lifetime = st.number_input("Expected Retention (months)", value=12, min_value=1)
        
        total_value = monthly_revenue * estimated_lifetime
        roi = ((total_value - retention_cost) / retention_cost) * 100
        
        if roi > 0:
            st.success(f"🎯 **ROI**: {roi:.1f}% (${total_value:.2f} value - ${retention_cost:.2f} cost)")
        else:
            st.warning(f"⚠️ **ROI**: {roi:.1f}% - Consider adjusting retention strategy")