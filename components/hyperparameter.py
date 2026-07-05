import os
import streamlit as st

from modules.preprocessor import preprocess_data
from modules.hyperparameter import optimize_model


def hyperparameter_page():

    st.title("⚙️ Hyperparameter Tuning")

    # --------------------------------------------------
    # Check Dataset
    # --------------------------------------------------

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first.")
        return

    # --------------------------------------------------
    # Check Trained Model
    # --------------------------------------------------

    if not os.path.exists("models/model_metadata.json"):
        st.error("❌ Please train a model first.")
        return

    df = st.session_state["df"]

    # --------------------------------------------------
    # Dataset Preview
    # --------------------------------------------------

    st.subheader("📂 Dataset Preview")

    st.dataframe(
        df.head(),
        width="stretch"
    )

    st.divider()

    # --------------------------------------------------
    # Dataset Summary
    # --------------------------------------------------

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
    # Target Selection
    # --------------------------------------------------

    target = st.selectbox(
        "🎯 Select Target Column",
        df.columns
    )

    st.divider()

    # --------------------------------------------------
    # Hyperparameter Optimization
    # --------------------------------------------------

    if st.button(
        "🚀 Optimize Best Model",
        type="primary"
    ):

        with st.spinner("Searching for the best hyperparameters..."):

            X, y = preprocess_data(
                df,
                target
            )

            model, score, params = optimize_model(
                X,
                y
            )

        st.success("🎉 Hyperparameter Optimization Completed!")

        st.divider()

        # --------------------------------------------------
        # Best Score
        # --------------------------------------------------

        st.subheader("🏆 Optimized Cross Validation Score")

        st.metric(
            "Best Score",
            f"{score:.4f}"
        )

        st.divider()

        # --------------------------------------------------
        # Best Parameters
        # --------------------------------------------------

        st.subheader("⚙️ Best Hyperparameters")

        st.json(params)

        st.divider()

        # --------------------------------------------------
        # Model Saved
        # --------------------------------------------------

        st.success("✅ Optimized model saved successfully!")

        st.info("📁 models/optimized_model.pkl")