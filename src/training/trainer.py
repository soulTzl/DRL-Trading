"""Training Script"""

import argparse
import yaml
from src.environment.trading_env import CryptoTradingEnvironment
from src.agents.ppo_agent import PPOAgent
from src.features.technical_indicators import calculate_indicators
import pandas as pd

def train_agent(config_path='config/model_config.yaml'):
    """Train PPO agent"""
    # Load config
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Load data
    df = pd.read_csv('data/raw/crypto_prices.csv')
    df = calculate_indicators(df)

    # Create environment
    env = CryptoTradingEnvironment(
        df,
        initial_balance=config['environment']['initial_balance'],
        lookback_window=config['environment']['lookback_window']
    )

    # Create agent
    agent = PPOAgent(
        env,
        learning_rate=config['agent']['learning_rate'],
        gamma=config['agent']['gamma']
    )

    # Train
    agent.train(n_episodes=400, batch_size=6000)

    # Save model
    agent.save('data/models/ppo_final.pt')

    print("Training complete!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='config/model_config.yaml')
    args = parser.parse_args()

    train_agent(args.config)
