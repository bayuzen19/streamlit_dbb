import streamlit as st
from utils.styling import create_main_header, create_section_header, create_metric_card, create_info_box
from utils.data_loader import load_data, get_dataset_summary
from config import FEATURE_DEFINITIONS

def show():
    """Display the project overview page"""
    st.markdown(create_main_header("Telco Customer Churn Analysis"), unsafe_allow_html=True)
    
    st.markdown(create_section_header("Project Description"), unsafe_allow_html=True)
    st.write("""
    This project analyzes customer churn patterns in a telecommunications company using machine learning techniques.
    The goal is to predict which customers are likely to churn and identify key factors that contribute to customer attrition.
    """)
    
    # Dataset Overview
    st.markdown(create_section_header("Dataset Overview"), unsafe_allow_html=True)
    
    df = load_data()
    if df is not None:
        summary = get_dataset_summary(df)
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.markdown(create_metric_card(f"{summary['total_customers']:,}", "Total Customers"), unsafe_allow_html=True)
        
        with col2:
            st.markdown(create_metric_card(f"{summary['churn_rate']:.1f}%", "Churn Rate"), unsafe_allow_html=True)
        
        with col3:
            st.markdown(create_metric_card(f"{summary['total_features']}", "Features"), unsafe_allow_html=True)
        
        with col4:
            st.markdown(create_metric_card(f"{summary['avg_tenure']:.1f}", "Avg Tenure (months)"), unsafe_allow_html=True)
        
        # Additional metrics
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown(create_metric_card(f"${summary['avg_monthly_charges']:.2f}", "Avg Monthly Charges"), unsafe_allow_html=True)
        
        with col2:
            st.markdown(create_metric_card(f"${summary['avg_total_charges']:.2f}", "Avg Total Charges"), unsafe_allow_html=True)
        
        with col3:
            retention_rate = 100 - summary['churn_rate']
            st.markdown(create_metric_card(f"{retention_rate:.1f}%", "Retention Rate", "success"), unsafe_allow_html=True)
    
    # Column Definitions
    st.markdown(create_section_header("Feature Definitions"), unsafe_allow_html=True)
    
    # Create tabs for different categories
    tab1, tab2, tab3, tab4 = st.tabs(["🏠 Demographics", "📞 Services", "💰 Billing", "🎯 Target"])
    
    with tab1:
        st.markdown("### Customer Demographics")
        demo_features = ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure"]
        for feature in demo_features:
            if feature in FEATURE_DEFINITIONS:
                st.write(f"**{feature}**: {FEATURE_DEFINITIONS[feature]}")
    
    with tab2:
        st.markdown("### Service Features")
        service_features = ["PhoneService", "MultipleLines", "InternetService", "OnlineSecurity", 
                          "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
        for feature in service_features:
            if feature in FEATURE_DEFINITIONS:
                st.write(f"**{feature}**: {FEATURE_DEFINITIONS[feature]}")
    
    with tab3:
        st.markdown("### Billing Information")
        billing_features = ["Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges"]
        for feature in billing_features:
            if feature in FEATURE_DEFINITIONS:
                st.write(f"**{feature}**: {FEATURE_DEFINITIONS[feature]}")
    
    with tab4:
        st.markdown("### Target Variable")
        st.write(f"**Churn**: {FEATURE_DEFINITIONS['Churn']}")
        st.markdown(create_info_box("""
        <p><strong>Business Impact:</strong> Customer churn directly affects revenue and growth. 
        Predicting churn allows the company to take proactive measures to retain valuable customers.</p>
        <p><strong>Cost Consideration:</strong> Acquiring new customers costs 5-7x more than retaining existing ones.</p>
        <p><strong>Revenue Impact:</strong> A 5% increase in retention can increase profits by 25-95%.</p>
        """), unsafe_allow_html=True)
    
    # Business Context
    st.markdown(create_section_header("Business Context"), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📈 Why Predict Churn?
        - **Revenue Protection**: Identify at-risk customers before they leave
        - **Cost Efficiency**: Focus retention efforts on high-value customers
        - **Competitive Advantage**: Proactive customer management
        - **Data-Driven Decisions**: Replace intuition with analytics
        """)
    
    with col2:
        st.markdown("""
        ### 🎯 Project Goals
        - **Accuracy**: Build high-performing prediction models
        - **Interpretability**: Understand key churn factors
        - **Actionability**: Provide clear recommendations
        - **Scalability**: Deploy for real-time predictions
        """)