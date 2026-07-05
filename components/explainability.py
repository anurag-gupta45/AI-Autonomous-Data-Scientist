import os
import streamlit as st

from modules.preprocessor import preprocess_data
from modules.explainability import (
    get_feature_importance,
    create_shap_summary,
    create_waterfall,
    explain_single_prediction
)


def explainability_page():

    st.title("🧠 Explainable AI (SHAP)")

    # --------------------------------------------------
    # Check Dataset
    # --------------------------------------------------

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first.")
        return

    # --------------------------------------------------
    # Check Model
    # --------------------------------------------------

    if not os.path.exists("models/best_model.pkl"):
        st.error("❌ No trained model found.")
        st.info("Please train a model first.")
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
    # Target Selection
    # --------------------------------------------------

    target = st.selectbox(
        "🎯 Select Target Column",
        df.columns
    )

    X, y = preprocess_data(df, target)

    st.divider()

    # --------------------------------------------------
    # Feature Importance
    # --------------------------------------------------

    st.subheader("📊 Feature Importance")

    importance = get_feature_importance(X)

    if importance is not None:

        st.dataframe(
            importance,
            width="stretch"
        )

        st.bar_chart(
            importance.set_index("Feature"),
            width="stretch"
        )

    else:

        st.info(
            "Current model does not support built-in feature importance."
        )

    st.divider()

    # --------------------------------------------------
    # SHAP Summary
    # --------------------------------------------------

    st.subheader("📈 SHAP Summary")

    if st.button("Generate SHAP Summary"):

        with st.spinner("Generating SHAP Summary..."):

            try:

                fig = create_shap_summary(X)

                st.pyplot(fig)

                st.success("SHAP Summary Generated!")

            except Exception as e:

                st.error(f"Error: {e}")

    st.divider()

    # --------------------------------------------------
    # Waterfall Plot
    # --------------------------------------------------

    st.subheader("🌊 Individual Prediction Explanation")

    row = st.number_input(
        "Row Number",
        min_value=0,
        max_value=len(X)-1,
        value=0
    )

    if st.button("Explain Prediction"):

        with st.spinner("Generating Waterfall Plot..."):

            try:

                fig = create_waterfall(
                    X,
                    row
                )

                st.pyplot(fig)

            except Exception as e:

                st.error(f"Error: {e}")

    st.divider()

    # --------------------------------------------------
    # Feature Contributions
    # --------------------------------------------------

    st.subheader("🔍 Feature Contributions")

    if st.button("Show Contributions"):

        try:

            contribution = explain_single_prediction(
                X,
                row
            )

            st.dataframe(
                contribution,
                width="stretch"
            )

        except Exception as e:

            st.error(f"Error: {e}")

    st.divider()

    # --------------------------------------------------
    # Dataset Statistics
    # --------------------------------------------------

    with st.expander("📈 Dataset Statistics"):

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", df.shape[0])

        c2.metric("Columns", df.shape[1])

        c3.metric("Features Used", X.shape[1])

    st.success("🎉 Explainability Completed!")