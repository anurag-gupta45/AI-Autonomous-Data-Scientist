import streamlit as st
import plotly.express as px

from modules.health_monitor import calculate_health_score


def health_monitor_page():

    st.title("❤️ Dataset Health Monitor")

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

    # --------------------------------------------------
    # Analyze Dataset
    # --------------------------------------------------

    if st.button(
        "❤️ Analyze Dataset",
        type="primary"
    ):

        with st.spinner("Analyzing dataset quality..."):

            score, report = calculate_health_score(
                df,
                target
            )

        st.divider()

        # --------------------------------------------------
        # Health Score
        # --------------------------------------------------

        st.subheader("⭐ Dataset Health Score")

        st.metric(
            "Health Score",
            f"{score}/100"
        )

        if score >= 90:

            st.success("🟢 Excellent dataset quality!")

        elif score >= 75:

            st.info("🟡 Good dataset quality.")

        elif score >= 50:

            st.warning("🟠 Average dataset quality.")

        else:

            st.error("🔴 Poor dataset quality.")

        st.divider()

        # --------------------------------------------------
        # Health Report
        # --------------------------------------------------

        st.subheader("📋 Health Report")

        report_df = report.copy()

        import pandas as pd

        report_df = pd.DataFrame(
            report,
            columns=["Metric", "Value"]
        )

        st.dataframe(
            report_df,
            width="stretch"
        )

        st.divider()

        # --------------------------------------------------
        # Health Chart
        # --------------------------------------------------

        fig = px.bar(
            report_df,
            x="Metric",
            y="Value",
            title="Dataset Health Metrics",
            color="Value"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

        st.divider()

        # --------------------------------------------------
        # Recommendations
        # --------------------------------------------------

        st.subheader("💡 Recommendations")

        if score == 100:

            st.success(
                "🎉 Your dataset is ready for Machine Learning!"
            )

        else:

            recommendations = []

            if df.isnull().sum().sum() > 0:
                recommendations.append(
                    "✔ Fill or remove missing values."
                )

            if df.duplicated().sum() > 0:
                recommendations.append(
                    "✔ Remove duplicate rows."
                )

            constant_cols = [
                col for col in df.columns
                if df[col].nunique() == 1
            ]

            if constant_cols:
                recommendations.append(
                    "✔ Remove constant columns."
                )

            if len(recommendations) == 0:
                recommendations.append(
                    "✔ Dataset looks healthy."
                )

            for rec in recommendations:
                st.write(rec)

        st.success("🎉 Dataset Health Analysis Completed!")