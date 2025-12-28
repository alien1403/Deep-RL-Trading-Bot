import streamlit as st
import os
from stable_baselines3.common.vec_env import DummyVecEnv

from core.env import TradingEnv
from core.indicators import load_and_preprocess_data
from core.agent import TradingAgent

def training_page():
    st.header("🛠️ Training Lab")
    
    if not os.path.exists("data"):
        st.error("No 'data' folder found.")
        return
        
    data_files = [f for f in os.listdir("data") if f.endswith(".csv")]
    if not data_files:
        st.warning("No CSV files found in 'data/' folder.")
        return
        
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Data Selection")
        selected_file = st.selectbox("Select Dataset", data_files)
        file_path = os.path.join("data", selected_file)
        window_size = st.number_input("Window Size", value=30, min_value=10, max_value=200)
    
    with col2:
        st.subheader("Model Configuration")
        model_type = st.selectbox("Model Type", ["PPO", "RecurrentPPO"])
        total_timesteps = st.number_input("Total Timesteps", value=10000, step=5000)
        learning_rate = st.number_input("Learning Rate", value=0.0003, format="%.5f")
        model_name = st.text_input("Model Name (Save As)", value="my_model")

    if st.button("🚀 Start Training"):
        with st.spinner("Training in progress..."):
            try:
                df = load_and_preprocess_data(file_path)
                env = TradingEnv(df, window_size=window_size)
                vec_env = DummyVecEnv([lambda: env])
                
                agent = TradingAgent(vec_env, model_type=model_type)
                agent.create_model(learning_rate=learning_rate)
                
                st.info(f"Training {model_type} on {len(df)} rows...")
                agent.train(total_timesteps=total_timesteps)
                
                if not os.path.exists("models"):
                    os.makedirs("models")
                
                save_path = os.path.join("models", model_name)
                agent.save(save_path)
                
                st.success(f"Training Complete! Model saved to {save_path}.zip")
                
            except Exception as e:
                st.error(f"An error occurred: {e}")
