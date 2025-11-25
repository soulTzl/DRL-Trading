"""Actor-Critic Network Architecture"""

import torch
import torch.nn as nn
from torch.distributions import Normal

class LSTMFeatureExtractor(nn.Module):
    """LSTM for temporal pattern extraction"""

    def __init__(self, input_dim, hidden_dim=64, num_layers=2):
        super(LSTMFeatureExtractor, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0
        )

        self.fc = nn.Linear(hidden_dim, 16)

    def forward(self, x):
        """Extract features"""
        lstm_out, (h_n, c_n) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        features = torch.relu(self.fc(last_hidden))
        return features

class ActorCriticNetwork(nn.Module):
    """Actor-Critic with shared LSTM feature extractor"""

    def __init__(self, obs_shape, n_actions):
        super(ActorCriticNetwork, self).__init__()

        sequence_length, feature_dim = obs_shape

        # Shared feature extractor
        self.feature_extractor = LSTMFeatureExtractor(
            input_dim=feature_dim,
            hidden_dim=64,
            num_layers=2
        )

        # Batch normalization
        self.bn = nn.BatchNorm1d(16)

        # Actor head
        self.actor_mean = nn.Sequential(
            nn.Linear(16, n_actions),
            nn.Tanh()
        )

        # Actor std (learnable)
        self.actor_log_std = nn.Parameter(
            torch.zeros(n_actions) - 0.5
        )

        # Critic head
        self.critic = nn.Sequential(
            nn.Linear(16, 1)
        )

    def forward(self, obs):
        """Forward pass"""
        features = self.feature_extractor(obs)
        features = self.bn(features)

        action_mean = self.actor_mean(features)
        action_std = torch.exp(self.actor_log_std).expand_as(action_mean)

        value = self.critic(features)

        return action_mean, action_std, value

    def get_action(self, obs, deterministic=False):
        """Sample action from policy"""
        action_mean, action_std, value = self.forward(obs)

        if deterministic:
            action = action_mean
            log_prob = None
        else:
            dist = Normal(action_mean, action_std)
            action = dist.sample()
            log_prob = dist.log_prob(action).sum(dim=-1, keepdim=True)

        return action, log_prob, value
