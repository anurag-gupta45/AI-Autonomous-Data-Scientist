import streamlit as st

from modules.problem_detector import analyze_target
from modules.preprocessor import preprocess_data
from modules.trainer import train_models
from modules.report_generator import generate_report


def report_page():

    st.title("📄 AI Report Generator")

    # --------------------------------------------------
    # Check Dataset
    # --------------------------------------------------

    if "df" not in st.session_state:
        st.warning("Please upload a dataset first.")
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

    st.divider()

    # --------------------------------------------------
    # Target Selection
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Generate Report
    # --------------------------------------------------

    if st.button(
        "📄 Generate AI Report",
        type="primary"
    ):

        with st.spinner("Generating PDF Report..."):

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
                    "Score": metric_name
                }
            )

            report_path = generate_report(
                dataset_shape=df.shape,
                target=target,
                results=results,
                problem_type=problem_type
            )

        st.success("🎉 Report Generated Successfully!")

        st.divider()

        # --------------------------------------------------
        # Download Report
        # --------------------------------------------------

        with open(report_path, "rb") as pdf:

            st.download_button(
                label="📥 Download PDF Report",
                data=pdf,
                file_name="AI_Data_Scientist_Report.pdf",
                mime="application/pdf"
            )

        st.divider()

        # --------------------------------------------------
        # Model Rankings
        # --------------------------------------------------

        st.subheader("🏆 Model Rankings")

        st.dataframe(
            results,
            width="stretch"
        )

        st.success("✅ PDF Report Ready!")