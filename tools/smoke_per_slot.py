"""Smoke test: drive WindAgent in per_slot_sample mode through the full
select_actions -> store_transition -> update_policy cycle with fake data
to catch shape bugs before the 5000-day runs.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.classes.wind_agent import WindAgent  # noqa: E402

CONFIG = {
    "name": "smoke",
    "strategy": "reinforcement_learning",
    "installed_capacity": 10,
    "bidding_curve": "wind",
    "elasticity_range_nok": 0,
    "price_zone": "NO3",
    "forecast_zone": "NO3",
    "per_slot_sample": True,
    "action_multipliers": [0.6, 0.8, 0.95, 1.0, 1.05, 1.2, 1.4],
    "hidden_dim": 64,
    "n_features": 6,
    "learning_rate": 1e-4,
    "batch_size": 32,
    "ppo_epochs": 2,
    "entropy_coef_start": 0.01,
    "entropy_coef_end": 0.001,
    "entropy_decay_days": 100,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_eps": 0.2,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
    "price_scale": 100.0,
    "initial_action_index": 3,
    "warmup_days": 2,
    "logit_temperature": 1.0,
    "device": "cpu",
}


def main() -> None:
    rng = np.random.default_rng(0)
    agent = WindAgent(CONFIG)

    n_days = 10
    for d in range(n_days):
        daystring = f"2024-01-{d+1:02d}"
        obs = rng.normal(size=(96, 6)).astype(np.float32)
        # forecast_fraction is feature 0; keep it positive so per-slot MWh > 0
        obs[:, 0] = rng.uniform(0.0, 1.0, size=96)

        action_idx, log_prob, value = agent.select_actions(obs)
        assert action_idx.shape == (96,), action_idx.shape
        assert log_prob.shape == (96,), log_prob.shape
        assert value.shape == (96,), value.shape

        # mimic the per-slot revenue populated by agents.py
        agent.DA_revenue[daystring] = rng.normal(size=96).astype(np.float32)
        agent.balancing_revenue[daystring] = rng.normal(size=96).astype(np.float32)

        agent.pending_obs[daystring] = obs
        agent.pending_actions[daystring] = action_idx
        agent.pending_log_probs[daystring] = log_prob
        agent.pending_values[daystring] = value

        agent.store_transition(daystring, done=(d == n_days - 1))

    # 10 days * 96 slots = 960 entries
    assert len(agent.buffer.rewards) == 960, len(agent.buffer.rewards)
    assert len(agent.buffer.obs) == 960
    assert len(agent.buffer.actions) == 960
    assert isinstance(agent.buffer.obs[0], np.ndarray)
    assert agent.buffer.obs[0].shape == (6,), agent.buffer.obs[0].shape

    agent.update_policy(last_value=0.0)
    assert len(agent.buffer.rewards) == 0, "buffer should be cleared"
    assert len(agent.training_history["updates"]) == 1
    metrics = agent.training_history["updates"][0]
    print("update metrics:", {k: round(v, 4) if isinstance(v, float) else v
                              for k, v in metrics.items()})

    # also exercise deterministic / sampled paths used by benchmarks
    obs = rng.normal(size=(96, 6)).astype(np.float32)
    obs[:, 0] = rng.uniform(0, 1, size=96)
    det = agent.select_actions_deterministic(obs)
    sam = agent.select_actions_sampled(obs, n_samples=4)
    assert det.shape == (96,), det.shape
    assert sam.shape == (4, 96), sam.shape

    print("OK — per_slot_sample smoke test passed")


if __name__ == "__main__":
    main()
