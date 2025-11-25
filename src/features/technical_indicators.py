"""Technical Indicator Calculation"""

import pandas as pd
import numpy as np

def calculate_indicators(df, crypto_name='BTC'):
    """
    Calculate technical indicators for a cryptocurrency.

    Uses TA-Lib when available, otherwise uses pandas calculations.
    """
    try:
        import talib
        use_talib = True
    except ImportError:
        use_talib = False
        print("TA-Lib not found, using pandas calculations")

    # Simple Moving Averages
    df[f'{crypto_name}_sma_30'] = df['close'].rolling(window=30).mean()
    df[f'{crypto_name}_sma_60'] = df['close'].rolling(window=60).mean()

    # RSI
    if use_talib:
        df[f'{crypto_name}_rsi'] = talib.RSI(df['close'], timeperiod=14)
    else:
        df[f'{crypto_name}_rsi'] = calculate_rsi(df['close'], 14)

    # Normalize RSI
    df[f'{crypto_name}_rsi'] = (df[f'{crypto_name}_rsi'] - 50) / 50

    # MACD
    if use_talib:
        macd, signal, hist = talib.MACD(df['close'])
        df[f'{crypto_name}_macd'] = macd
    else:
        df[f'{crypto_name}_macd'] = calculate_macd(df['close'])

    # CCI
    if use_talib:
        df[f'{crypto_name}_cci'] = talib.CCI(
            df['high'], df['low'], df['close'], timeperiod=20
        )
    else:
        df[f'{crypto_name}_cci'] = calculate_cci(df, 20)

    df[f'{crypto_name}_cci'] = df[f'{crypto_name}_cci'] / 100

    # Fill NaN values
    df = df.fillna(method='bfill').fillna(0)

    return df

def calculate_rsi(prices, period=14):
    """Calculate RSI using pandas"""
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def calculate_macd(prices, fast=12, slow=26, signal=9):
    """Calculate MACD using pandas"""
    ema_fast = prices.ewm(span=fast).mean()
    ema_slow = prices.ewm(span=slow).mean()
    macd = ema_fast - ema_slow
    return macd

def calculate_cci(df, period=20):
    """Calculate CCI using pandas"""
    tp = (df['high'] + df['low'] + df['close']) / 3
    sma = tp.rolling(window=period).mean()
    mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
    cci = (tp - sma) / (0.015 * mad)
    return cci
