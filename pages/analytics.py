import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from utils.styling import create_main_header, create_section_header, create_metric_card
from utils.data_loader import load_data, prepare_numerical_data
from config import CHART_COLORS

def show():
    """Display the data analytics page"""
    st.markdown(create_main_header("Exploratory Data Analysis"), unsafe_allow_html=True)
    
    df = load_data()
    if df is None:
        st.error("Could not load data. Please ensure raw_churn.csv is available.")
        st.stop()
    
    # Basic Statistics
    st.markdown(create_section_header("Dataset Summary"), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📈 Numerical Features")
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
        st.dataframe(df[numerical_cols].describe())
    
    with col2:
        st.subheader("📊 Churn Distribution")
        churn_counts = df['Churn'].value_counts()
        fig = px.pie(values=churn_counts.values, names=churn_counts.index, 
                    title="Customer Churn Distribution",
                    color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    # Churn Analysis
    st.markdown(create_section_header("Churn Analysis by Features"), unsafe_allow_html=True)
    
    # Create subplot for categorical features
    tab1, tab2, tab3 = st.tabs(["👥 Demographics", "📋 Services", "💳 Financial"])
    
    with tab1:
        show_demographic_analysis(df)
    
    with tab2:
        show_service_analysis(df)
    
    with tab3:
        show_financial_analysis(df)
    
    # Correlation Analysis
    st.markdown(create_section_header("Feature Correlations"), unsafe_allow_html=True)
    
    # Prepare numerical data for correlation
    numerical_df = prepare_numerical_data(df)
    
    # Calculate correlation matrix
    corr_matrix = numerical_df.corr()
    
    # Create heatmap
    fig = px.imshow(corr_matrix, 
                    title="Feature Correlation Matrix",
                    color_continuous_scale='RdBu_r',
                    aspect='auto')
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)
    
    # Key Insights
    show_key_insights()

def show_demographic_analysis(df):
    """Show demographic analysis charts"""
    col1, col2 = st.columns(2)
    
    with col1:
        # Gender vs Churn
        fig = px.histogram(df, x='gender', color='Churn', 
                         title='Churn by Gender', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Senior Citizen vs Churn
        df['SeniorCitizen_label'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
        fig = px.histogram(df, x='SeniorCitizen_label', color='Churn',
                         title='Churn by Senior Citizen Status', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Partner vs Churn
        fig = px.histogram(df, x='Partner', color='Churn',
                         title='Churn by Partner Status', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Dependents vs Churn
        fig = px.histogram(df, x='Dependents', color='Churn',
                         title='Churn by Dependents', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)

def show_service_analysis(df):
    """Show service analysis charts"""
    col1, col2 = st.columns(2)
    
    with col1:
        # Internet Service vs Churn
        fig = px.histogram(df, x='InternetService', color='Churn',
                         title='Churn by Internet Service', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Contract vs Churn
        fig = px.histogram(df, x='Contract', color='Churn',
                         title='Churn by Contract Type', barmode='group',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    # Payment Method
    fig = px.histogram(df, x='PaymentMethod', color='Churn',
                     title='Churn by Payment Method', barmode='group',
                     color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
    fig.update_xaxes(tickangle=45)
    st.plotly_chart(fig, use_container_width=True)

def show_financial_analysis(df):
    """Show financial analysis charts"""
    col1, col2 = st.columns(2)
    
    with col1:
        # Monthly Charges Distribution
        fig = px.histogram(df, x='MonthlyCharges', color='Churn',
                         title='Monthly Charges Distribution by Churn',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Tenure Distribution
        fig = px.histogram(df, x='tenure', color='Churn',
                         title='Tenure Distribution by Churn',
                         color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    # Box plots for detailed analysis
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.box(df, x='Churn', y='MonthlyCharges',
                    title='Monthly Charges by Churn Status',
                    color='Churn',
                    color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.box(df, x='Churn', y='TotalCharges',
                    title='Total Charges by Churn Status',
                    color='Churn',
                    color_discrete_sequence=[CHART_COLORS['primary'], CHART_COLORS['secondary']])
        st.plotly_chart(fig, use_container_width=True)

def show_key_insights():
    """Display key insights from the analysis"""
    st.markdown(create_section_header("Key Insights"), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### 📈 High Churn Risk Factors:
        - **Contract Type**: Month-to-month contracts show significantly higher churn rates
        - **Internet Service**: Fiber optic customers have higher churn compared to DSL
        - **Payment Method**: Electronic check payment correlates with higher churn
        - **Demographics**: Senior citizens show slightly elevated churn rates
        - **Tenure**: New customers (< 12 months) are at highest risk
        """)
    
    with col2:
        st.markdown("""
        ### 📉 Low Churn Risk Factors:
        - **Long Tenure**: Customers with 24+ months tenure are highly loyal
        - **Contract Commitment**: Two-year contracts have very low churn rates
        - **Family Status**: Customers with partners and dependents stay longer
        - **Service Bundle**: Multiple services reduce churn probability
        - **Auto Payments**: Automatic payment methods indicate loyalty
        """)
    
    # Business recommendations
    st.markdown("""
    ### 💡 Business Recommendations:
    1. **Focus on New Customers**: Implement strong onboarding and early engagement programs
    2. **Promote Long-term Contracts**: Offer incentives for annual/biennial commitments
    3. **Service Bundling**: Cross-sell additional services to increase switching costs
    4. **Payment Optimization**: Encourage automatic payment methods
    5. **Family Plans**: Develop attractive packages for customers with dependents
    """)