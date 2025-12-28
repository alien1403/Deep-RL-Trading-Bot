import pandas as pd
import numpy as np
import ta

def load_and_preprocess_data(csv_path: str):
    """
    Loads data and adds technical indicators using 'ta' library.
    """
    try:
        df = pd.read_csv(csv_path, parse_dates=True, index_col='Gmt time')
    except Exception:
        df = pd.read_csv(csv_path)
        if 'Gmt time' in df.columns:
            df['Gmt time'] = pd.to_datetime(df['Gmt time'])
            df.set_index('Gmt time', inplace=True)
        elif 'Date' in df.columns:
             df['Date'] = pd.to_datetime(df['Date'])
             df.set_index('Date', inplace=True)
    
    df.sort_index(inplace=True)
    
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    df.dropna(subset=['Close'], inplace=True)
    
    # Indicators
    df['rsi_14'] = ta.momentum.RSIIndicator(close=df['Close'], window=14).rsi()
    
    macd = ta.trend.MACD(close=df['Close'])
    df['MACD_12_26_9'] = macd.macd()
    df['MACDh_12_26_9'] = macd.macd_diff()
    df['MACDs_12_26_9'] = macd.macd_signal()
    
    bb = ta.volatility.BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BBU_20_2.0'] = bb.bollinger_hband()
    df['BBM_20_2.0'] = bb.bollinger_mavg()
    df['BBL_20_2.0'] = bb.bollinger_lband()
    
    df['atr'] = ta.volatility.AverageTrueRange(high=df['High'], low=df['Low'], close=df['Close'], window=14).average_true_range()
    
    df['ma_50'] = ta.trend.SMAIndicator(close=df['Close'], window=50).sma_indicator()
    df['ma_200'] = ta.trend.SMAIndicator(close=df['Close'], window=200).sma_indicator()

    df['log_ret'] = np.log(df['Close'] / df['Close'].shift(1))
    
    df.dropna(inplace=True)
    
    return df
