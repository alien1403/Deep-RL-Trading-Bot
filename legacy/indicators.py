import pandas as pd
import pandas_ta as ta

import numpy as np

def load_and_preprocess_data(csv_path):
    df = pd.read_csv(csv_path, parse_dates=True, index_col='Gmt time')
    df.sort_index(inplace=True)
    
    # --- Existing Indicators ---
    df['rsi_14'] = ta.rsi(df['Close'], length=14)
    df['ma_20'] = ta.sma(df['Close'], length=20)
    df['ma_50'] = ta.sma(df['Close'], length=50)
    df['atr'] = ta.atr(df['High'], df['Low'], df['Close'], length=14)
    df['ma_20_slope'] = df['ma_20'].diff()
    
    # --- New Indicators ---
    # MACD
    macd = ta.macd(df['Close'])
    df = pd.concat([df, macd], axis=1)
    
    # Bollinger Bands
    bbands = ta.bbands(df['Close'], length=20, std=2)
    df = pd.concat([df, bbands], axis=1)
    
    # Log Returns (for stationarity)
    df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # --- Data Cleaning ---
    df.dropna(inplace=True)
    
    return df
    