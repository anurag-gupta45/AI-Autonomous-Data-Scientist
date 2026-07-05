import streamlit as st
import plotly.express as px

from modules.problem_detector import analyze_target
from modules.preprocessor import preprocess_data
from modules.feature_selection import select_best_features


def feature_selection_page():

    st.title("🎯 Feature Selection")

    # ----------------------------------------
    # Check Dataset
    # ----------------------------------------

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first.")
        return

    df = st.session_state["df"]

    # ----------------------------------------
    # Dataset Preview
    # ----------------------------------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        df.head(),
        width="stretch"
    )

    st.divider()

    # ----------------------------------------
    # Target Selection
    # ----------------------------------------

    target = st.selectbox(
        "🎯 Select Target Column",
        df.columns
    )

    target_info = analyze_target(df[target])

    problem_type = target_info["Problem Type"]

    st.success(
        f"Detected Problem Type: **{problem_type}**"
    )

    st.divider()

    # ----------------------------------------
    # Number of Features
    # ----------------------------------------

    num_features = st.slider(
        "Select Number of Top Features",
        min_value=1,
        max_value=min(20, len(df.columns) - 1),
        value=5
    )

    # ----------------------------------------
    # Feature Selection
    # ----------------------------------------

    if st.button("🚀 Analyze Features"):

        with st.spinner("Selecting Best Features..."):

            X, y = preprocess_data(
                df,
                target
            )

            selected = select_best_features(
                X,
                y,
                problem_type,
                num_features
            )

        st.success("✅ Feature Selection Completed")

        st.divider()

        # ----------------------------------------
        # Results Table
        # ----------------------------------------

        st.subheader("🏆 Top Selected Features")

        st.dataframe(
            selected,
            width="stretch"
        )

        st.divider()

        # ----------------------------------------
        # Feature Importance Chart
        # ----------------------------------------

        fig = px.bar(
            selected,
            x="Feature",
            y="Score",
            color="Score",
            text="Score",
            title="Feature Importance"
        )

        fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside"
        )

        fig.update_layout(
            height=550
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )