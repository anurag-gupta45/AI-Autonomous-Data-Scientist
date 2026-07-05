import streamlit as st

from modules.problem_detector import analyze_target
from modules.preprocessor import preprocess_data
from modules.trainer import train_models
from modules.ai_insights import generate_ai_insights


def ai_insights_page():

    st.title("🤖 AI Dataset Insights")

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

    target_info = analyze_target(df[target])

    problem_type = target_info["Problem Type"]

    st.success(
        f"🧠 Detected Problem Type: **{problem_type}**"
    )

    st.divider()

    # --------------------------------------------------
    # Generate AI Insights
    # --------------------------------------------------

    if st.button(
        "🤖 Generate AI Insights",
        type="primary"
    ):

        with st.spinner("AI is analyzing your dataset..."):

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

            insights = generate_ai_insights(
                df,
                results,
                target
            )

        st.success("🎉 AI Analysis Completed!")

        st.divider()

        # --------------------------------------------------
        # AI Insights
        # --------------------------------------------------

        st.subheader("🧠 AI Recommendations")

        for i, insight in enumerate(insights, start=1):

            st.info(f"{i}. {insight}")

        st.divider()

        # --------------------------------------------------
        # Model Rankings
        # --------------------------------------------------

        st.subheader("🏆 Model Rankings")

        st.dataframe(
            results,
            width="stretch"
        )

        best = results.iloc[0]

        st.success(
            f"""
🏆 **Best Model:** {best['Model']}

📊 **{metric_name}:**
{best[metric_name]:.4f}
"""
        )