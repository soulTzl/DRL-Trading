"""Performance Metrics Calculation"""

import numpy as np
import pandas as pd

def calculate_sharpe_ratio(returns, risk_free_rate=0.0):
    """Calculate Sharpe ratio"""
    excess_returns = returns - risk_free_rate
    if excess_returns.std() == 0:
        return 0
    return excess_returns.mean() / excess_returns.std() * np.sqrt(252)

def calculate_sortino_ratio(returns, risk_free_rate=0.0):
    """Calculate Sortino ratio"""
    excess_returns = returns - risk_free_rate
    downside_returns = returns[returns < 0]
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0
    return excess_returns.mean() / downside_returns.std() * np.sqrt(252)

def calculate_max_drawdown(portfolio_values):
    """Calculate maximum drawdown"""
    cummax = np.maximum.accumulate(portfolio_values)
    drawdown = (portfolio_values - cummax) / cummax
    return drawdown.min()

def calculate_metrics(portfolio_history):
    """Calculate all performance metrics"""
    values = pd.Series([p['value'] for p in portfolio_history])
    returns = values.pct_change().dropna()

    metrics = {
        'total_return': (values.iloc[-1] - values.iloc[0]) / values.iloc[0],
        'sharpe_ratio': calculate_sharpe_ratio(returns),
        'sortino_ratio': calculate_sortino_ratio(returns),
        'max_drawdown': calculate_max_drawdown(values.values),
        'volatility': returns.std() * np.sqrt(252)
    }

    return metrics
