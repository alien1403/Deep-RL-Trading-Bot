import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from typing import Tuple, Dict

class TradingEnv(gym.Env):
    metadata = {'render_modes': ['human', 'system', 'none'], 'render_fps': 10}

    def __init__(self, df: pd.DataFrame, window_size: int = 30, initial_balance: float = 10000.0, commission: float = 0.0002):
        super(TradingEnv, self).__init__()
        
        self.df = df
        self.window_size = window_size
        self.initial_balance = initial_balance
        self.commission = commission
        
        self.obs_cols = [
            'log_ret', 'rsi_14', 'atr', 'ma_50', 'ma_200',
            'MACD_12_26_9', 'MACDh_12_26_9', 'MACDs_12_26_9', 
            'BBL_20_2.0', 'BBM_20_2.0', 'BBU_20_2.0'          
        ]
        
        self.valid_cols = [c for c in self.obs_cols if c in self.df.columns]
        
        self.action_space = spaces.Discrete(3) # 0=Hold, 1=Buy, 2=Sell
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, 
            shape=(self.window_size, len(self.valid_cols)), 
            dtype=np.float32
        )
        
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self.current_step = self.window_size
        self.balance = self.initial_balance
        self.equity = self.initial_balance
        self.position = None
        self.entry_price = 0.0
        self.history = []
        self.terminated = False
        self.truncated = False
        
        return self._get_observation(), self._get_info()

    def _get_observation(self):
        end = self.current_step
        start = end - self.window_size
        obs = self.df.iloc[start:end][self.valid_cols].values
        return obs.astype(np.float32)

    def _get_info(self):
        return {
            'step': self.current_step,
            'equity': self.equity,
            'balance': self.balance,
            'position': self.position
        }

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        current_price = self.df.iloc[self.current_step]['Close']
        reward = 0.0
        
        if action == 1: # Buy
            if self.position == 'short':
                pnl = (self.entry_price - current_price) / self.entry_price - self.commission
                self.balance *= (1 + pnl)
                self.position = None
                reward += pnl * 10
            
            if self.position is None:
                self.position = 'long'
                self.entry_price = current_price
                self.balance *= (1 - self.commission)
        
        elif action == 2: # Sell
            if self.position == 'long':
                pnl = (current_price - self.entry_price) / self.entry_price - self.commission
                self.balance *= (1 + pnl)
                self.position = None
                reward += pnl * 10 

            if self.position is None:
                self.position = 'short'
                self.entry_price = current_price
                self.balance *= (1 - self.commission)

        if self.position == 'long':
            unrealized_pnl = (current_price - self.entry_price) / self.entry_price
            self.equity = self.balance * (1 + unrealized_pnl)
        elif self.position == 'short':
            unrealized_pnl = (self.entry_price - current_price) / self.entry_price
            self.equity = self.balance * (1 + unrealized_pnl)
        else:
            self.equity = self.balance
            
        self.current_step += 1
        
        if self.current_step >= len(self.df) - 1 or self.equity < self.initial_balance * 0.5:
            self.terminated = True
        
        if self.equity < self.initial_balance * 0.5:
            reward -= 10

        self.history.append(self.equity)
        
        return self._get_observation(), reward, self.terminated, self.truncated, self._get_info()

    def render(self):
        render_window = 100
        start = max(0, self.current_step - render_window)
        end = self.current_step
        
        window_df = self.df.iloc[start:end]
        
        fig = go.Figure(data=[go.Candlestick(x=window_df.index,
                        open=window_df['Open'],
                        high=window_df['High'],
                        low=window_df['Low'],
                        close=window_df['Close'])])
        
        fig.update_layout(title=f'Step {self.current_step} - Equity: {self.equity:.2f}', xaxis_rangeslider_visible=False)
        return fig
