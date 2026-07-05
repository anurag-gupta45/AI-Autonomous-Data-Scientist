import os
import streamlit as st
import pandas as pd
import plotly.express as px

from modules.problem_detector import analyze_target
from modules.preprocessor import preprocess_data
from modules.trainer import train_models


def training_page():

    st.title("🤖 Model Training")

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

    st.subheader("📂 Dataset Preview")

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
        f"🧠 Detected Problem Type: **{problem_type}**"
    )

    # ----------------------------------------
    # Target Analysis
    # ----------------------------------------

    st.subheader("🧠 Target Analysis")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Unique Values",
            target_info["Unique Values"]
        )

    with c2:
        st.metric(
            "Missing Values",
            target_info["Missing Values"]
        )

    with c3:
        st.metric(
            "Data Type",
            target_info["Data Type"]
        )

    if problem_type == "Classification":

        st.divider()

        st.subheader("📊 Class Distribution")

        class_df = pd.DataFrame(
            target_info["Classes"].items(),
            columns=["Class", "Count"]
        )

        st.dataframe(
            class_df,
            width="stretch"
        )

    st.divider()

    # ----------------------------------------
    # Train Models
    # ----------------------------------------

    if st.button(
        "🚀 Train Models",
        type="primary"
    ):

        with st.spinner("Training models..."):

            X, y = preprocess_data(
                df,
                target
            )

            results, best_model = train_models(
                X,
                y,
                problem_type
            )

        metric_name = (
            "Accuracy"
            if problem_type == "Classification"
            else "R² Score"
        )

        results = results.rename(
            columns={
                "Score": metric_name,
                "CV Mean": "5-Fold CV Mean",
                "CV Std": "CV Std Dev"
            }
        )

        # ----------------------------------------
        # Rankings
        # ----------------------------------------

        st.subheader("🏆 Model Rankings")

        st.dataframe(
            results.style.format({
                metric_name: "{:.4f}",
                "5-Fold CV Mean": "{:.4f}",
                "CV Std Dev": "{:.4f}"
            }),
            width="stretch"
        )

        best = results.iloc[0]

        st.success(
            f"""
### 🏆 Best Model

**Model:** {best['Model']}

**{metric_name}:** {best[metric_name]:.4f}

**5-Fold CV Mean:** {best['5-Fold CV Mean']:.4f}

**CV Std Dev:** {best['CV Std Dev']:.4f}
"""
        )

        # ----------------------------------------
        # Saved Files
        # ----------------------------------------

        st.subheader("💾 Saved Artifacts")

        col1, col2 = st.columns(2)

        with col1:

            st.success("✅ best_model.pkl")

            st.success("✅ feature_columns.pkl")

        with col2:

            st.success("✅ model_metadata.json")

            if os.path.exists("models/label_mapping.pkl"):
                st.success("✅ label_mapping.pkl")

        st.divider()

        # ----------------------------------------
        # Performance Chart
        # ----------------------------------------

        st.subheader("📈 Model Performance")

        fig = px.bar(
            results,
            x="Model",
            y=metric_name,
            color=metric_name,
            text=metric_name,
            title="Model Performance Comparison"
        )

        fig.update_traces(
            texttemplate="%{text:.4f}"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.divider()

        # ----------------------------------------
        # Cross Validation
        # ----------------------------------------

        st.subheader("🔁 Cross Validation")

        cv_fig = px.bar(
            results,
            x="Model",
            y="5-Fold CV Mean",
            color="5-Fold CV Mean",
            text="5-Fold CV Mean",
            title="5-Fold Cross Validation"
        )

        cv_fig.update_traces(
            texttemplate="%{text:.4f}"
        )

        st.plotly_chart(
            cv_fig,
            width="stretch"
        )

        st.success("🎉 Model Training Completed Successfully!")