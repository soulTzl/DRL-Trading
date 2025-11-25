"""Custom Gym Trading Environment for Cryptocurrency Trading"""

import gym
from gym import spaces
import numpy as np
import pandas as pd

class CryptoTradingEnvironment(gym.Env):
    """
    Custom trading environment following OpenAI Gym interface.

    State Space:
        - OHLCV data for N cryptocurrencies
        - Technical indicators (SMA, RSI, MACD, etc.)
        - Portfolio holdings and cash balance

    Action Space:
        - Continuous: [-1, 1] for each asset (sell to buy)

    Reward:
        - Portfolio value change at each step
    """

    def __init__(self, df, initial_balance=1000000, 
                 lookback_window=12, max_trade_pct=0.1):
        super(CryptoTradingEnvironment, self).__init__()

        self.df = df
        self.initial_balance = initial_balance
        self.lookback_window = lookback_window
        self.max_trade_pct = max_trade_pct

        # Extract cryptocurrency list
        self.crypto_list = self._extract_crypto_list()
        self.n_cryptos = len(self.crypto_list)

        # Define action space
        self.action_space = spaces.Box(
            low=-1, high=1, 
            shape=(self.n_cryptos,), 
            dtype=np.float32
        )

        # Define observation space
        n_price_features = 5  # OHLCV
        n_tech_indicators = 7
        n_features_per_crypto = n_price_features + n_tech_indicators

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(lookback_window, 
                   n_features_per_crypto * self.n_cryptos + self.n_cryptos + 1),
            dtype=np.float32
        )

        # Initialize state
        self.reset()

    def reset(self):
        """Reset environment to initial state"""
        self.holdings = np.zeros(self.n_cryptos)
        self.balance = self.initial_balance
        self.portfolio_value = self.initial_balance
        self.current_step = self.lookback_window
        self.portfolio_history = []
        self.trade_history = []

        return self._get_observation()

    def step(self, action):
        """
        Execute one time step.

        Args:
            action: Array of shape (n_cryptos,) with values in [-1, 1]

        Returns:
            observation, reward, done, info
        """
        # Store previous value
        prev_portfolio_value = self.portfolio_value

        # Execute trades
        self._execute_trades(action)

        # Move to next step
        self.current_step += 1

        # Calculate new portfolio value
        current_prices = self._get_current_prices()
        holdings_value = np.sum(self.holdings * current_prices)
        self.portfolio_value = self.balance + holdings_value

        # Calculate reward
        reward = self.portfolio_value - prev_portfolio_value
        reward = self._normalize_reward(reward)

        # Check if done
        done = self.current_step >= len(self.df) - 1
        done = done or self.portfolio_value <= 0

        # Get observation
        observation = self._get_observation()

        # Info
        info = {
            'portfolio_value': self.portfolio_value,
            'balance': self.balance,
            'holdings': self.holdings.copy()
        }

        self.portfolio_history.append(self.portfolio_value)

        return observation, reward, done, info

    def _execute_trades(self, action):
        """Execute trades based on action vector"""
        current_prices = self._get_current_prices()
        trading_fee = 0.001  # 0.1%

        for i, crypto_action in enumerate(action):
            if abs(crypto_action) < 0.01:
                continue

            trade_direction = np.sign(crypto_action)
            trade_intensity = abs(crypto_action)

            if trade_direction > 0:  # Buy
                max_trade_value = self.portfolio_value * self.max_trade_pct
                available_cash = self.balance
                trade_value = min(max_trade_value * trade_intensity, available_cash)

                fee = trade_value * trading_fee
                quantity = (trade_value - fee) / current_prices[i]

                if quantity > 0:
                    self.holdings[i] += quantity
                    self.balance -= trade_value

            else:  # Sell
                max_quantity = self.holdings[i]
                sell_quantity = max_quantity * trade_intensity

                if sell_quantity > 0:
                    proceeds = sell_quantity * current_prices[i]
                    fee = proceeds * trading_fee
                    net_proceeds = proceeds - fee

                    self.holdings[i] -= sell_quantity
                    self.balance += net_proceeds

    def _get_observation(self):
        """Construct observation state"""
        start_idx = self.current_step - self.lookback_window
        end_idx = self.current_step

        window_data = self.df.iloc[start_idx:end_idx].copy()

        # Extract features (simplified)
        features = window_data[['close', 'volume']].values

        # Add portfolio state
        portfolio_state = np.concatenate([
            self.holdings / self.initial_balance,
            [self.balance / self.initial_balance]
        ])

        # Combine
        observation = np.concatenate([
            features.flatten(),
            np.tile(portfolio_state, (self.lookback_window, 1)).flatten()
        ])

        # Reshape to match observation space
        obs_shape = self.observation_space.shape
        observation = observation[:np.prod(obs_shape)]
        observation = observation.reshape(obs_shape)

        return observation.astype(np.float32)

    def _get_current_prices(self):
        """Get current prices for all cryptocurrencies"""
        current_row = self.df.iloc[self.current_step]
        prices = [current_row.get('close', 1.0)] * self.n_cryptos
        return np.array(prices)

    def _extract_crypto_list(self):
        """Extract list of cryptocurrencies from dataframe"""
        return ['BTC', 'ETH', 'BCH', 'XRP', 'LTC']

    def _normalize_reward(self, reward):
        """Normalize reward"""
        return reward / self.initial_balance
