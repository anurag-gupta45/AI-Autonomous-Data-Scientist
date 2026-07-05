
import os
import streamlit as st

from components.upload import upload_page
from components.sidebar import sidebar
from components.header import hero
from components.cards import dashboard_cards
from components.cleaning import cleaning_page
from components.eda import eda_page
from components.feature_selection import feature_selection_page
from components.training import training_page
from components.prediction import prediction_page
from components.evaluation import evaluation_page
from components.explainability import explainability_page
from components.report import report_page
from components.health_monitor import health_monitor_page
from components.ai_insights import ai_insights_page
from components.hyperparameter import hyperparameter_page

# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="AI Autonomous Data Scientist",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# Load CSS
# --------------------------------------------------

if os.path.exists("assets/style.css"):

    with open("assets/style.css") as f:

        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )

# --------------------------------------------------
# Sidebar
# --------------------------------------------------

page = sidebar()
st.write("Selected Page:", repr(page))

# --------------------------------------------------
# HOME
# --------------------------------------------------

if page == "🏠 Home":

    hero()

    st.divider()

    dashboard_cards()

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🚀 Workflow")

        st.success("① Upload Dataset")

        st.success("② Data Cleaning")

        st.success("③ Exploratory Data Analysis")

        st.success("④ Feature Selection")

        st.success("⑤ Model Training")

        st.success("⑥ Hyperparameter Tuning")

        st.success("⑦ Model Evaluation")

        st.success("⑧ Prediction")

        st.success("⑨ Explainability")

        st.success("⑩ AI Insights")

        st.success("⑪ Health Monitor")

        st.success("⑫ Generate Report")

    with col2:

        st.subheader("✨ Features")

        st.checkbox("Automatic Preprocessing", value=True)

        st.checkbox("AutoML Training", value=True)

        st.checkbox("Cross Validation", value=True)

        st.checkbox("Hyperparameter Tuning", value=True)

        st.checkbox("Feature Selection", value=True)

        st.checkbox("Prediction", value=True)

        st.checkbox("Explainability", value=True)

        st.checkbox("PDF Reports", value=True)

        st.checkbox("Dataset Health", value=True)

    st.divider()

    st.subheader("🛠 Tech Stack")

    c1, c2, c3, c4, c5, c6 = st.columns(6)

    c1.info("Python")

    c2.info("Streamlit")

    c3.info("Pandas")

    c4.info("Scikit-Learn")

    c5.info("Plotly")

    c6.info("SHAP")

    st.divider()

    st.success("👈 Select any module from the sidebar to begin.")
# --------------------------------------------------
# Upload Dataset
# --------------------------------------------------

elif page == "📂 Upload Dataset":

    upload_page()
# --------------------------------------------------
# Data Cleaning
# --------------------------------------------------

elif page == "🧹 Data Cleaning":

    cleaning_page()
elif page == "📊 Exploratory Data Analysis":

    eda_page()
elif page == "🎯 Feature Selection":

    feature_selection_page()
elif page == "🤖 Model Training":

    training_page()

elif page == "🔮 Prediction":

    prediction_page()
elif page == "📈 Model Evaluation":

    evaluation_page()
elif page == "🧠 Explainability":

    explainability_page()
elif page == "📄 Generate Report":

    report_page()
elif page == "❤️ Health Monitor":

    health_monitor_page()
elif page == "✨ AI Insights":

    ai_insights_page()
elif page == "⚙️ Hyperparameter Tuning":

    hyperparameter_page()