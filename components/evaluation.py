import os
import streamlit as st
import plotly.express as px

from modules.preprocessor import preprocess_data
from modules.evaluator import evaluate_model


def evaluation_page():

    st.title("📈 Model Evaluation")

    # ----------------------------------------
    # Check Dataset
    # ----------------------------------------

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first.")
        return

    if not os.path.exists("models/best_model.pkl"):
        st.error("❌ No trained model found.")
        st.info("Please train a model first.")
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

    st.divider()

    # ----------------------------------------
    # Evaluate
    # ----------------------------------------

    if st.button(
        "📈 Evaluate Model",
        type="primary"
    ):

        with st.spinner("Evaluating model..."):

            X, y = preprocess_data(
                df,
                target
            )

            metrics, cm, report = evaluate_model(
                X,
                y
            )

        st.success("✅ Model evaluated successfully!")

        st.divider()

        # ----------------------------------------
        # Metrics
        # ----------------------------------------

        st.subheader("📊 Evaluation Metrics")

        cols = st.columns(len(metrics))

        for i, (key, value) in enumerate(metrics.items()):

            cols[i].metric(
                key,
                f"{value:.4f}"
            )

        st.divider()

        # ----------------------------------------
        # Confusion Matrix
        # ----------------------------------------

        if cm is not None:

            st.subheader("🧩 Confusion Matrix")

            fig = px.imshow(
                cm,
                text_auto=True,
                color_continuous_scale="Blues",
                title="Confusion Matrix"
            )

            st.plotly_chart(
                fig,
                width="stretch"
            )

            st.divider()

        # ----------------------------------------
        # Classification Report
        # ----------------------------------------

        if report is not None:

            st.subheader("📄 Classification Report")

            st.dataframe(
                report,
                width="stretch"
            )

        st.success("🎉 Evaluation Completed!")