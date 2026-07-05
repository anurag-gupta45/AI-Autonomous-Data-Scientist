import streamlit as st
import plotly.express as px
from utils.data_manager import load_data


def eda_page():

    st.title("📊 Exploratory Data Analysis")

    df = load_data()

    if df is None:
        st.warning("Please upload a dataset first.")
        return

    # --------------------------------------------------
    # Dataset Preview
    # --------------------------------------------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df.head(),
        width="stretch"
    )

    st.divider()

    # --------------------------------------------------
    # Dataset Summary
    # --------------------------------------------------

    st.subheader("📈 Dataset Summary")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.metric("Rows", df.shape[0])

    with c2:
        st.metric("Columns", df.shape[1])

    with c3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with c4:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    st.divider()

    # --------------------------------------------------
    # Summary Statistics
    # --------------------------------------------------

    st.subheader("📑 Summary Statistics")

    st.dataframe(
        df.describe(include="all"),
        width="stretch"
    )

    st.divider()

    # --------------------------------------------------
    # Histogram
    # --------------------------------------------------

    numeric_columns = df.select_dtypes(include="number").columns.tolist()

    if len(numeric_columns) > 0:

        st.subheader("📊 Histogram")

        selected = st.selectbox(
            "Select Numeric Column",
            numeric_columns
        )

        fig = px.histogram(
            df,
            x=selected,
            title=f"Distribution of {selected}"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.divider()

        # --------------------------------------------------
        # Box Plot
        # --------------------------------------------------

        st.subheader("📦 Box Plot")

        fig2 = px.box(
            df,
            y=selected,
            title=f"Box Plot of {selected}"
        )

        st.plotly_chart(
            fig2,
            width="stretch"
        )

    else:

        st.info("No numeric columns available for visualization.")