import os
import streamlit as st
import pandas as pd

from modules.predictor import predict_dataset


def prediction_page():

    st.title("🔮 Model Prediction")

    # ----------------------------------------
    # Check Model
    # ----------------------------------------

    if not os.path.exists("models/best_model.pkl"):

        st.error("❌ No trained model found!")

        st.info("Please train a model first.")

        return

    st.success("✅ Trained model loaded successfully.")

    st.divider()

    # ----------------------------------------
    # Upload Dataset
    # ----------------------------------------

    uploaded_file = st.file_uploader(
        "📂 Upload CSV File for Prediction",
        type=["csv"]
    )

    if uploaded_file is None:
        return

    df = pd.read_csv(uploaded_file)

    st.subheader("📋 Uploaded Dataset")

    st.dataframe(
        df.head(),
        width="stretch"
    )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.divider()

    # ----------------------------------------
    # Prediction
    # ----------------------------------------

    if st.button(
        "🚀 Predict",
        type="primary"
    ):

        with st.spinner("Generating predictions..."):

            try:

                result = predict_dataset(df)

                st.success("🎉 Prediction Completed Successfully!")

                st.divider()

                st.subheader("🔮 Prediction Results")

                st.dataframe(
                    result,
                    width="stretch"
                )

                st.divider()

                csv = result.to_csv(index=False).encode("utf-8")

                st.download_button(
                    label="📥 Download Predictions",
                    data=csv,
                    file_name="predictions.csv",
                    mime="text/csv"
                )

            except Exception as e:

                st.error(f"❌ {e}")