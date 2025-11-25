"""Proximal Policy Optimization Agent"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from .actor_critic import ActorCriticNetwork

class PPOAgent:
    """PPO Agent for trading"""

    def __init__(self, env, learning_rate=5e-6, gamma=0.99, 
                 gae_lambda=0.95, clip_epsilon=0.2):

        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon

        # Network
        obs_shape = env.observation_space.shape
        n_actions = env.action_space.shape[0]

        self.network = ActorCriticNetwork(obs_shape, n_actions)
        self.optimizer = optim.Adam(
            self.network.parameters(), 
            lr=learning_rate
        )

        self.training_history = {
            'actor_loss': [],
            'critic_loss': [],
            'total_loss': []
        }

    def train(self, n_episodes=400, batch_size=6000):
        """Train the agent using PPO"""
        for episode in range(n_episodes):
            # Collect batch
            batch = self._collect_batch(batch_size)

            # Compute GAE
            advantages = self._compute_gae(
                batch['rewards'], 
                batch['values'], 
                batch['dones']
            )

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Multiple epochs of optimization
            for _ in range(10):
                loss_dict = self._calculate_ppo_loss(batch, advantages)

                self.optimizer.zero_grad()
                loss_dict['total_loss'].backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
                self.optimizer.step()

            # Log metrics
            if episode % 10 == 0:
                print(f"Episode {episode}, Loss: {loss_dict['total_loss'].item():.4f}")

    def _collect_batch(self, batch_size):
        """Collect experiences"""
        observations = []
        actions = []
        log_probs = []
        rewards = []
        values = []
        dones = []

        obs = self.env.reset()
        episode_reward = 0

        for _ in range(batch_size):
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)

            with torch.no_grad():
                action, log_prob, value = self.network.get_action(obs_tensor)

            next_obs, reward, done, info = self.env.step(action.numpy()[0])

            observations.append(obs)
            actions.append(action.numpy()[0])
            log_probs.append(log_prob.item() if log_prob is not None else 0)
            rewards.append(reward)
            values.append(value.item())
            dones.append(done)

            episode_reward += reward
            obs = next_obs

            if done:
                obs = self.env.reset()
                episode_reward = 0

        return {
            'observations': torch.FloatTensor(np.array(observations)),
            'actions': torch.FloatTensor(np.array(actions)),
            'log_probs': torch.FloatTensor(np.array(log_probs)),
            'rewards': torch.FloatTensor(np.array(rewards)),
            'values': torch.FloatTensor(np.array(values)),
            'dones': torch.FloatTensor(np.array(dones))
        }

    def _compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation"""
        advantages = torch.zeros_like(rewards)
        last_advantage = 0

        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]

            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            last_advantage = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_advantage
            advantages[t] = last_advantage

        return advantages

    def _calculate_ppo_loss(self, batch, advantages):
        """Calculate PPO loss"""
        # Forward pass
        action_mean, action_std, value = self.network(batch['observations'])

        # Calculate new log probabilities
        from torch.distributions import Normal
        dist = Normal(action_mean, action_std)
        new_log_probs = dist.log_prob(batch['actions']).sum(dim=-1)

        # Ratio
        ratio = torch.exp(new_log_probs - batch['log_probs'])

        # Clipped surrogate loss
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        actor_loss = -torch.min(surr1, surr2).mean()

        # Value loss
        returns = advantages + batch['values']
        critic_loss = nn.MSELoss()(value.squeeze(), returns)

        # Entropy bonus
        entropy = dist.entropy().mean()

        # Total loss
        total_loss = actor_loss + 1.0 * critic_loss - 0.01 * entropy

        return {
            'actor_loss': actor_loss,
            'critic_loss': critic_loss,
            'total_loss': total_loss
        }

    def save(self, path):
        """Save model"""
        torch.save(self.network.state_dict(), path)

    def load(self, path):
        """Load model"""
        self.network.load_state_dict(torch.load(path))
