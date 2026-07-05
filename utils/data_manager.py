import streamlit as st

def save_data(df):
    st.session_state["df"] = df

def load_data():
    return st.session_state.get("df", None)