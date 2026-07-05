import streamlit as st
import pandas as pd


def upload_page():

    st.title("📂 Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        df = pd.read_csv(uploaded_file)

        st.session_state["df"] = df

        st.success("✅ Dataset uploaded successfully!")

        st.subheader("Dataset Preview")

        st.dataframe(
            df.head(),
            width="stretch"
        )

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric("Rows", df.shape[0])

        with c2:
            st.metric("Columns", df.shape[1])

        with c3:
            st.metric(
                "Missing Values",
                int(df.isnull().sum().sum())
            )