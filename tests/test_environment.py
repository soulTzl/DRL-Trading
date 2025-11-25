"""Test Trading Environment"""

import pytest
import numpy as np
import pandas as pd
from src.environment.trading_env import CryptoTradingEnvironment

def create_test_data():
    """Create simple test data"""
    dates = pd.date_range('2023-01-01', periods=100)
    df = pd.DataFrame({
        'date': dates,
        'close': np.random.randn(100).cumsum() + 100,
        'volume': np.random.randint(1000, 10000, 100)
    })
    return df

def test_environment_reset():
    """Test environment reset"""
    df = create_test_data()
    env = CryptoTradingEnvironment(df, lookback_window=10)

    obs = env.reset()

    assert obs is not None
    assert env.portfolio_value == env.initial_balance
    assert env.current_step == env.lookback_window

def test_environment_step():
    """Test environment step"""
    df = create_test_data()
    env = CryptoTradingEnvironment(df, lookback_window=10)

    obs = env.reset()
    action = np.array([0.5, -0.3, 0.0, 0.2, -0.1])

    next_obs, reward, done, info = env.step(action)

    assert next_obs is not None
    assert isinstance(reward, (int, float))
    assert isinstance(done, bool)
    assert 'portfolio_value' in info
