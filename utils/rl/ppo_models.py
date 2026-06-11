import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

class ActorCriticDiscrete96(nn.Module):
    def __init__(self, n_features, n_actions, hidden_dim=256, logit_temperature=1.0):
        super().__init__()
        self.n_actions = n_actions
        self.logit_temperature = float(logit_temperature)

        self.shared = nn.Sequential(
            nn.Linear(96 * n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.actor_head = nn.Linear(hidden_dim, 96 * n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def _encode(self, obs): #get this explained
        # obs shape: (batch, 96, n_features)
        x = obs.reshape(obs.shape[0], -1)
        x = self.shared(x)
        return x

    def get_logits_and_value(self, obs):
        x = self._encode(obs)
        logits = self.actor_head(x).view(obs.shape[0], 96, self.n_actions)
        value = self.critic_head(x).squeeze(-1)
        return logits, value

    def act(self, obs):
        logits, value = self.get_logits_and_value(obs)
        dist = Categorical(logits=logits / self.logit_temperature)
        actions = dist.sample()                       # shape: (batch, 96)
        log_prob = dist.log_prob(actions).mean(dim=-1)  # mean over slots — keeps ratio well-scaled
        return actions, log_prob, value

    def evaluate_actions(self, obs, actions):
        logits, value = self.get_logits_and_value(obs)
        dist = Categorical(logits=logits / self.logit_temperature)
        log_prob = dist.log_prob(actions).mean(dim=-1)  # mean, not sum
        entropy = dist.entropy().mean(dim=-1)            # mean, not sum
        return log_prob, entropy, value
    


class ActorCriticPerSlot(nn.Module):
    """Per-slot actor-critic: each 15-min slot is an independent sample.

    Input is shape (B, n_features) where B is any batch size — typically 96
    slots-from-one-day at action-selection time, or batch_size mixed slots
    during PPO updates. Produces (B, n_actions) logits and (B,) values.
    """

    def __init__(self, n_features, n_actions, hidden_dim=128, logit_temperature=1.0):
        super().__init__()
        self.n_actions = n_actions
        self.logit_temperature = float(logit_temperature)

        self.shared = nn.Sequential(
            nn.Linear(n_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.actor_head = nn.Linear(hidden_dim, n_actions)
        self.critic_head = nn.Linear(hidden_dim, 1)

    def get_logits_and_value(self, obs):
        x = self.shared(obs)
        logits = self.actor_head(x)
        value = self.critic_head(x).squeeze(-1)
        return logits, value

    def act(self, obs):
        logits, value = self.get_logits_and_value(obs)
        dist = Categorical(logits=logits / self.logit_temperature)
        actions = dist.sample()
        log_prob = dist.log_prob(actions)
        return actions, log_prob, value

    def evaluate_actions(self, obs, actions):
        logits, value = self.get_logits_and_value(obs)
        dist = Categorical(logits=logits / self.logit_temperature)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy, value


class RolloutBuffer:
    def __init__(self):
        self.obs = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []

    def add(self, obs, action, reward, done, log_prob, value):
        self.obs.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)

    def clear(self):
        self.obs.clear()
        self.actions.clear()
        self.rewards.clear()
        self.dones.clear()
        self.log_probs.clear()
        self.values.clear()