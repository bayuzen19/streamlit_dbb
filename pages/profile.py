import streamlit as st
from utils.styling import create_main_header, create_section_header, create_info_box

def show():
    """Display the profile page"""
    st.markdown(create_main_header("Bayuzen Ahmad"), unsafe_allow_html=True)
    st.markdown(create_section_header("Data & AI Specialist"), unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown(create_info_box("""
        <h3>📧 Contact Information</h3>
        <p><strong>Email:</strong> bayuzen19@gmail.com</p>
        <p><strong>Phone:</strong> +62 853 5417 2133</p>
        <p><strong>Location:</strong> Jakarta Metropolitan Area</p>
        <p><strong>LinkedIn:</strong> linkedin.com/in/bayuzenahmad/</p>
        <p><strong>GitHub:</strong> github.com/bayuzenahmad</p>
        """), unsafe_allow_html=True)
    
    st.markdown(create_section_header("Professional Summary"), unsafe_allow_html=True)
    st.write("""
    Innovative and results-driven Data and AI Specialist with over 4 years of experience in developing and deploying
    end-to-end machine learning, AI, and data analytics solutions across industries including banking,
    manufacturing, retail, and technology. Proven expertise in Tableau, Power BI, Microsoft Azure, LangChain, and
    MLOps, with a strong track record in delivering production-ready pipelines for forecasting, document processing,
    and conversational AI.
    """)
    
    # Experience
    st.markdown(create_section_header("Recent Experience"), unsafe_allow_html=True)
    
    experiences = [
        {
            "company": "Metrodata, Jakarta",
            "position": "AI Engineer",
            "period": "Dec 2024 – Present",
            "achievements": [
                "Developed end-to-end pipeline integrating OpenAI, OCR, and Azure Cosmos DB",
                "Built custom chatbot solutions using Azure Cognitive Services and LangChain",
                "Created automated document processing and translation pipelines"
            ]
        },
        {
            "company": "Farmbyte, Remote Kuala Lumpur",
            "position": "Machine Learning Engineer", 
            "period": "Aug 2024 – Feb 2025",
            "achievements": [
                "Built forecasting pipelines using Prophet and Skforecast",
                "Developed scalable backend services with FastAPI",
                "Implemented CI/CD pipelines using Docker, Airflow, and Kubernetes"
            ]
        },
        {
            "company": "Astra Isuzu Motor Indonesia, Bekasi",
            "position": "Data Scientist",
            "period": "Nov 2023 – Apr 2024",
            "achievements": [
                "Developed time series forecasting model for 21,000+ materials with 90%+ accuracy",
                "Implemented automated model selection pipeline",
                "Optimized inventory management through predictive analytics"
            ]
        }
    ]
    
    for exp in experiences:
        with st.expander(f"{exp['position']} at {exp['company']} ({exp['period']})"):
            for achievement in exp['achievements']:
                st.write(f"• {achievement}")
    
    # Skills
    st.markdown(create_section_header("Technical Skills"), unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Programming & ML**
        - Python, SQL, R, PySpark
        - Scikit-learn, TensorFlow, PyTorch
        - LangChain, OpenAI, Azure AI
        
        **Data Visualization**
        - Power BI, Tableau, Plotly
        - Streamlit, Dash
        """)
    
    with col2:
        st.markdown("""
        **MLOps & Cloud**
        - Docker, Kubernetes, Airflow
        - Azure, GCP, AWS
        - FastAPI, REST APIs
        
        **Databases & Tools**
        - PostgreSQL, MongoDB, Cosmos DB
        - Git, GitHub, VS Code
        """)
    
    # Certifications
    st.markdown(create_section_header("Certifications"), unsafe_allow_html=True)
    
    certifications = [
        "Microsoft Certified: Azure AI Engineer Associate",
        "Microsoft Certified: Azure Fundamentals", 
        "Certified Associate Data Scientist – BNSP Indonesia"
    ]
    
    for cert in certifications:
        st.write(f"🏆 {cert}")