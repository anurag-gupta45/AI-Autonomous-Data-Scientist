import streamlit as st
from utils.data_manager import load_data, save_data


def cleaning_page():

    st.title("🧹 Data Cleaning")

    df = load_data()

    if df is None:
        st.warning("Please upload a dataset first.")
        return

    st.subheader("📋 Dataset Preview")
    st.dataframe(df.head(), width="stretch")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col2:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    st.divider()

    st.subheader("Missing Values by Column")
    st.dataframe(
        df.isnull().sum().reset_index().rename(
            columns={
                "index": "Column",
                0: "Missing Values"
            }
        ),
        width="stretch"
    )

    st.divider()

    col1, col2, col3 = st.columns(3)

    # -------------------------------------
    # Remove Duplicate Rows
    # -------------------------------------

    with col1:

        if st.button("🗑 Remove Duplicates"):

            df = df.drop_duplicates()

            save_data(df)

            st.success("Duplicate rows removed successfully!")

            st.rerun()

    # -------------------------------------
    # Fill Missing Values
    # -------------------------------------

    with col2:

        if st.button("📊 Fill Numeric Missing"):

            numeric_cols = df.select_dtypes(include="number").columns

            for col in numeric_cols:
                df[col] = df[col].fillna(
                    df[col].median()
                )

            save_data(df)

            st.success("Numeric missing values filled!")

            st.rerun()

    # -------------------------------------
    # Drop Missing Rows
    # -------------------------------------

    with col3:

        if st.button("❌ Remove Missing Rows"):

            df = df.dropna()

            save_data(df)

            st.success("Rows with missing values removed!")

            st.rerun()

    st.divider()

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Cleaned Dataset",
        data=csv,
        file_name="cleaned_dataset.csv",
        mime="text/csv"
    )