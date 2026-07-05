import streamlit as st


def footer():
    st.divider()

    st.markdown(
        """
        <div style="text-align:center; color:gray; padding:10px;">
            <b>🤖 AI Autonomous Data Scientist</b><br>
            Version 1.0<br>
            Built with ❤️ using Streamlit, Scikit-Learn, Pandas & Plotly
        </div>
        """,
        unsafe_allow_html=True
    )