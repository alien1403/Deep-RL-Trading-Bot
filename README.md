# 📈 Deep RL Trading Bot

A professional-grade Reinforcement Learning trading platform built with **Gymnasium**, **Stable-Baselines3**, and **Streamlit**.

## 🚀 Features
- **Advanced Environment**: Custom Gymnasium environment with spread, commission, and realistic trading logic.
- **Algorithms**: Support for **PPO** and **RecurrentPPO** (LSTM) for time-series memory.
- **Interactive UI**: Web-based dashboard to train agents and visualize backtests.
- **Backtesting Suite**: Interactive Plotly charts, Equity Curves, Max Drawdown, and Return Distribution analysis.

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/rl-trading-bot.git
   cd rl-trading-bot
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## 🏃 Usage

Run the web application:
```bash
streamlit run app.py
```

### Workflow
1. **Training**: Upload your OHLC data (CSV) to `data/` folder, select it in the UI, and start training.
2. **Backtesting**: Go to the Backtest page, select your trained model, and analyze performance with interactive charts.

## 📂 Structure
- `core/`: RL environment and feature engineering logic.
- `components/`: UI components for Training and Backtesting.
- `models/`: Saved trained models.
- `data/`: Market data storage.

## 📝 License
MIT License
