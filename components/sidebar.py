import streamlit as st



def sidebar():

    # ----------------------------
    # Initialize page
    # ----------------------------

    if "page" not in st.session_state:
        st.session_state.page = "🏠 Home"

    # ----------------------------
    # Logo
    # ----------------------------

    st.sidebar.image(
        "https://img.icons8.com/fluency/96/artificial-intelligence.png",
        width=80
    )

    st.sidebar.title("AI ADS")
    st.sidebar.caption("AI Autonomous Data Scientist")

    st.sidebar.divider()

    st.sidebar.subheader("🚀 Navigation")

    # ----------------------------
    # Navigation Buttons
    # ----------------------------

    pages = [
        "🏠 Home",
        "📂 Upload Dataset",
        "🧹 Data Cleaning",
        "📊 Exploratory Data Analysis",
        "🎯 Feature Selection",
        "🤖 Model Training",
        "⚙️ Hyperparameter Tuning",
        "📈 Model Evaluation",
        "🔮 Prediction",
        "🧠 Explainability",
        "✨ AI Insights",
        "❤️ Health Monitor",
        "📄 Generate Report",
    ]

    for p in pages:
        if st.sidebar.button(p, use_container_width=True):
            st.session_state.page = p

    st.sidebar.divider()
    st.sidebar.success("Version 2.0")

    return st.session_state.page