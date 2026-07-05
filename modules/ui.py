import os
import streamlit as st


def page_config(title, icon):
    """
    Common configuration for all pages.
    """

    if os.path.exists("assets/style.css"):
        with open("assets/style.css") as f:
            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )

    with st.sidebar:

        st.image(
            "https://img.icons8.com/fluency/96/artificial-intelligence.png",
            width=70
        )

        st.title("AI ADS")

        st.caption("AI Autonomous Data Scientist")

        st.divider()

        st.success("AutoML Platform")

        st.info("Navigate using the menu.")

    st.title(f"{icon} {title}")

    st.divider()


def section(title):
    st.markdown(f"## {title}")


def success(message):
    st.success(message)


def info(message):
    st.info(message)


def footer():

    st.divider()

    st.markdown(
        """
        <center>

        <b>🤖 AI Autonomous Data Scientist</b>

        <br>

        Version 1.0

        <br>

        Built using Streamlit • Scikit-Learn • Plotly • Pandas

        </center>
        """,
        unsafe_allow_html=True
    )