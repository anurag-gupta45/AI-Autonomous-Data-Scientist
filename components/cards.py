import streamlit as st


def dashboard_cards():

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric(
            "🤖 Algorithms",
            "11"
        )

    with c2:
        st.metric(
            "⚡ AutoML",
            "Ready"
        )

    with c3:
        st.metric(
            "📄 Reports",
            "PDF"
        )

    with c4:
        st.metric(
            "🚀 Version",
            "2.0"
        )