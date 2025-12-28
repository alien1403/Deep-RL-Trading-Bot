import streamlit as st
import os
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from stable_baselines3.common.vec_env import DummyVecEnv

from core.env import TradingEnv
from core.indicators import load_and_preprocess_data
from core.agent import TradingAgent

def backtest_page():
    st.header("📊 Backtest Suite")
    
    if not os.path.exists("data") or not os.path.exists("models"):
        st.warning("Please ensure both 'data' and 'models' directories exist and contain files.")
        return

    data_files = [f for f in os.listdir("data") if f.endswith(".csv")]
    model_files = [f for f in os.listdir("models") if f.endswith(".zip")]
    
    col1, col2, col3 = st.columns(3)
    with col1:
        selected_data = st.selectbox("Select Test Data", data_files, index=0 if data_files else None)
    with col2:
        selected_model_file = st.selectbox("Select Model", model_files)
    with col3:
        model_type = st.selectbox("Model Architecture", ["PPO", "RecurrentPPO"])
    
    window_size = st.number_input("Window Size (must match training)", value=30)
    
    if st.button("▶️ Run Backtest") and selected_data and selected_model_file:
        file_path = os.path.join("data", selected_data)
        model_full_path = os.path.join("models", selected_model_file)
        
        with st.spinner("Running Backtest..."):
            try:
                df = load_and_preprocess_data(file_path)
                env = TradingEnv(df, window_size=window_size)
                vec_env = DummyVecEnv([lambda: env])
                
                agent = TradingAgent(vec_env, model_type=model_type)
                agent.load(model_full_path)
                
                obs = vec_env.reset()
                done = False
                equity_curve = []
                actions = []
                
                while True:
                    action, _ = agent.model.predict(obs, deterministic=True)
                    obs, _, done, info = vec_env.step(action)
                    equity_curve.append(info[0]['equity'])
                    actions.append(action[0])
                    if done[0]:
                        break
                
                # --- Metrics ---
                equity_curve = np.array(equity_curve)
                initial_equity = env.initial_balance
                final_equity = equity_curve[-1]
                total_return = (final_equity - initial_equity) / initial_equity * 100
                
                # Max Drawdown
                peak = np.maximum.accumulate(equity_curve)
                drawdown = (equity_curve - peak) / peak
                max_drawdown = drawdown.min() * 100
                
                # Win Rate (approximate based on actions, simplistic view)
                # Ideally, we track actual trade outcomes in the env info
                buy_signals = sum(1 for a in actions if a == 1)
                sell_signals = sum(1 for a in actions if a == 2)
                
                st.success("Backtest Complete!")
                
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Total Return", f"{total_return:.2f}%")
                m2.metric("Final Equity", f"${final_equity:.2f}")
                m3.metric("Max Drawdown", f"{max_drawdown:.2f}%")
                m4.metric("Trades (Buy/Sell)", f"{buy_signals} / {sell_signals}")

                # --- Plots ---
                
                # Main Chart
                fig = make_subplots(rows=2, cols=1, shared_xaxes=True, 
                                    vertical_spacing=0.05, subplot_titles=('Price', 'Equity'),
                                    row_width=[0.2, 0.7])
                
                plot_df = df.iloc[window_size : window_size + len(equity_curve)]
                
                fig.add_trace(go.Candlestick(
                    x=plot_df.index,
                    open=plot_df['Open'], high=plot_df['High'],
                    low=plot_df['Low'], close=plot_df['Close'],
                    name='Price'
                ), row=1, col=1)
                
                fig.add_trace(go.Scatter(
                    x=plot_df.index, y=equity_curve,
                    line=dict(color='purple', width=2),
                    name='Equity'
                ), row=2, col=1)
                
                fig.update_layout(height=800, xaxis_rangeslider_visible=False)
                st.plotly_chart(fig, use_container_width=True)
                
                # Returns Distribution
                returns = pd.Series(equity_curve).pct_change().dropna()
                fig_dist = px.histogram(returns, nbins=50, title="Return Distribution", labels={'value': 'Return'})
                st.plotly_chart(fig_dist, use_container_width=True)
                
            except Exception as e:
                st.error(f"Backtest error: {e}")
