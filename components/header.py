import streamlit as st


def hero():

    st.markdown(
        """
        <div style="
            background: linear-gradient(90deg,#2563eb,#4f46e5);
            padding:30px;
            border-radius:15px;
            color:white;
        ">

        <h1>🤖 AI Autonomous Data Scientist</h1>

        <p style="font-size:18px;">
        End-to-End AutoML Platform for Data Analysis,
        Machine Learning, Explainability and AI Insights.
        </p>

        </div>
        """,
        unsafe_allow_html=True
    )