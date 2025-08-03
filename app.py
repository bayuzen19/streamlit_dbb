import streamlit as st
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from pages import profile, overview, analytics, performance, prediction
from utils.styling import apply_custom_css

st.set_page_config(
    page_title="Telco Churn Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Hide HANYA file navigation, bukan semua sidebar
st.markdown("""
<style>
    [data-testid="stSidebarNav"] {display: none;}
</style>
""", unsafe_allow_html=True)

apply_custom_css()

# Navigation dari pages
st.sidebar.title("🚀 Navigation")
page = st.sidebar.selectbox(
    "Choose a page:",
    ["👨‍💼 Profile", "📋 Project Overview", "📊 Data Analytics", "🎯 Model Performance", "🔮 Prediction"]
)

if page == "👨‍💼 Profile":
    profile.show()
elif page == "📋 Project Overview":
    overview.show()
elif page == "📊 Data Analytics":
    analytics.show()
elif page == "🎯 Model Performance":
    performance.show()
elif page == "🔮 Prediction":
    prediction.show()

st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666;'>
    <p>Built with ❤️ by Bayuzen Ahmad | Telco Churn Analysis Dashboard</p>
</div>
""", unsafe_allow_html=True)