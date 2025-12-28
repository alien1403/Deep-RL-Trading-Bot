import streamlit as st
import os

st.set_page_config(
    page_title="RL Trading Bot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main { background-color: #f5f5f5; }
    .stButton>button { width: 100%; }
</style>
""", unsafe_allow_html=True)

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Training", "Backtest"])

if page == "Dashboard":
    st.title("🤖 RL Trading Bot Dashboard")
    st.write("Welcome to the Advanced RL Trading System.")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric(label="System Status", value="Active")
    with col2:
        model_files = [f for f in os.listdir("models") if f.endswith(".zip")] if os.path.exists("models") else []
        st.metric(label="Saved Models", value=len(model_files))
    with col3:
        data_files = [f for f in os.listdir("data") if f.endswith(".csv")] if os.path.exists("data") else []
        st.metric(label="Datasets", value=len(data_files))
        
    st.image("https://images.unsplash.com/photo-1611974765270-ca12586343bb?ixlib=rb-1.2.1&auto=format&fit=crop&w=1350&q=80", caption="Trading AI")

elif page == "Training":
    from components.training import training_page
    training_page()

elif page == "Backtest":
    from components.backtest import backtest_page
    backtest_page()
