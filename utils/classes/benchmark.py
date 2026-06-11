"""Deterministic benchmark-day evaluator for RL learning curves.

After every PPO update, each RL wind agent is replayed against a small set of
fixed wind days (selected at simulation start to span the realised wind
distribution). Everything outside the agent's policy is held constant across
calls, so any change in revenue is attributable to learning rather than to
environment noise.

Two action modes are exercised on every call:
  - greedy (argmax of policy logits) — the headline learning-signal line.
  - sampled (n_samples draws from the categorical policy) — gives a mean ± std
    band that reflects the actual stochastic policy.

Other agents bid according to `opponent_mode`:
  - "forecast"  : non-eval wind agents bid forecast × 1.0; hydro/consumer
                  use their normal bid curves (deterministic anyway).
  - "current"   : non-eval RL wind agents bid greedy-argmax of their CURRENT
                  policy weights, so the benchmark drifts with co-learning.
"""

from __future__ import annotations

import copy
import numpy as np
import pandas as pd
import torch


class Benchmark:
    def __init__(self, config: dict, data, agents, run):
        self.config = config
        self.data = data
        self.agents = agents
        self.run = run

        bench_cfg = config.get("benchmarks", {}) or {}
        self.enabled = bool(bench_cfg.get("enabled", False))
        if not self.enabled:
            self.days = []
            return

        self.quantiles = list(bench_cfg.get(
            "quantiles", [0.05, 0.25, 0.50, 0.75, 0.95]
        ))
        self.labels = list(bench_cfg.get(
            "labels",
            ["very_low_wind", "low_wind", "mid_wind", "high_wind", "very_high_wind"],
        ))
        self.explicit_dates = bench_cfg.get("explicit_dates", None)
        self.n_samples = int(bench_cfg.get("n_samples", 16))
        self.opponent_mode = bench_cfg.get("opponent_mode", "forecast")
        self.seed = int(bench_cfg.get("seed", 1337))

        # settlement config — mirror what Run uses for training, so benchmark
        # revenues are directly comparable to training_history["daily"].
        bal_cfg = config.get("environment", {}).get("balancing", {})
        self.settlement_mode = bal_cfg.get("settlement_mode", "single_price")
        self.penalty_multiplier = float(bal_cfg.get("penalty_multiplier", 1.3))

        # which agents are RL — these are the ones we benchmark
        self.rl_agent_keys = [
            k for k, a in self.agents.agents.items()
            if getattr(a, "learning", False)
        ]

        if not self.rl_agent_keys:
            self.enabled = False
            self.days = []
            return

        # reference zone for capacity-factor selection
        first_rl_agent = self.agents.agents[self.rl_agent_keys[0]]
        self.reference_zone = first_rl_agent.config["price_zone"]

        self.days = self._select_benchmark_days()
        self._evaluations_done = 0

        # one-time freeze: prev-day context + reference revenue per (agent, day)
        self.frozen_obs = {}              # (agent_key, daystring) -> obs ndarray (96, n_features)
        self.reference_revenue = {}       # (agent_key, daystring) -> NOK (multiplier=1.0 policy)
        self._real_results_cache = {}     # daystring -> _calculate_real_prices output
        self._build_frozen_contexts()

        labels_dates = ", ".join(
            f"{d['label']}={d['daystring']} (cf={d['cf']:.2f})" for d in self.days
        )
        print(f"Benchmark: selected {len(self.days)} days — {labels_dates}")

    # ------------------------------------------------------------------ setup

    def _select_benchmark_days(self):
        zone = self.reference_zone
        actual = self.data.wind_data["actual"].get(zone, {})
        cap = self.data.wind_data["zone_capacity"].get(zone, 0.0) or 1.0

        # need a previous day in the data dict to build observation features
        available = sorted(actual.keys())
        available_set = set(available)

        def prev(d):
            return (pd.to_datetime(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        # explicit override path
        if self.explicit_dates:
            picks = []
            for label, d in zip(self.labels, self.explicit_dates):
                p = prev(d)
                if d not in available_set or p not in available_set:
                    print(f"Benchmark: skipping explicit date {d} (missing data or prev day)")
                    continue
                cf = float(np.mean(actual[d])) / cap
                picks.append({"label": label, "daystring": d, "prev_daystring": p, "cf": cf})
            return picks

        # quantile-based auto-pick
        eligible = [d for d in available if prev(d) in available_set]
        if not eligible:
            return []

        cf_arr = np.array([float(np.mean(actual[d])) / cap for d in eligible])
        target_cfs = np.quantile(cf_arr, self.quantiles)

        picks = []
        for label, target in zip(self.labels, target_cfs):
            i = int(np.argmin(np.abs(cf_arr - target)))
            d = eligible[i]
            picks.append({
                "label": label,
                "daystring": d,
                "prev_daystring": prev(d),
                "cf": float(cf_arr[i]),
            })
        return picks

    def _build_frozen_contexts(self):
        """For each benchmark day, run a one-off prev-day clearing to harvest
        prices and per-agent prev_schedule / prev_imbalance. Then build the
        cached observation tensor per (RL agent, day).
        """
        for bday in self.days:
            prev_d = bday["prev_daystring"]
            target_d = bday["daystring"]

            # Forecast uncertainty for prev day (used as a context feature).
            # This call is idempotent and side-effect-only-on-its-own-dict.
            prev_uncertainty = {}
            for agent_key, agent in self.agents.agents.items():
                if hasattr(agent, "compute_and_store_forecast_uncertainty"):
                    snapshot = agent.forecast_uncertainty.get(prev_d, None)
                    agent.compute_and_store_forecast_uncertainty(self.data, prev_d)
                    prev_uncertainty[agent_key] = agent.forecast_uncertainty[prev_d].copy()
                    # restore prior value (or remove if absent) to avoid polluting
                    if snapshot is None:
                        agent.forecast_uncertainty.pop(prev_d, None)
                    else:
                        agent.forecast_uncertainty[prev_d] = snapshot
                else:
                    prev_uncertainty[agent_key] = np.zeros(96, dtype=np.float32)

            # Baseline clearing of prev day: all wind agents bid forecast × 1.0,
            # hydro / consumer use their normal curves. No side effects on agent state.
            bid_curves = self._build_bidding_curves_baseline(prev_d)
            extra_demand_bids = self._collect_hydro_demand_bids(prev_d)
            prev_da_results = self.run._clear_da_market(
                bid_curves, prev_d,
                extra_demand_bids=extra_demand_bids,
                write_schedules=False,
            )
            prev_balancing_results = self._form_balancing_prices_for(prev_d, prev_da_results)
            prev_spot = prev_da_results["spot_prices"]
            prev_bal = prev_balancing_results["balancing_prices"]
            prev_dispatch = prev_da_results["dispatch"]
            prev_real_production = prev_balancing_results["real_production"]

            # Per-agent prev_schedule / prev_imbalance / prev_imbalance_cost
            # from the baseline clearing.
            prev_schedule = {}
            prev_imbalance = {}
            prev_imbalance_cost = {}
            for agent_key, agent in self.agents.agents.items():
                sched = np.asarray(prev_dispatch.get(agent_key, np.zeros(96)), dtype=np.float32)
                real_prod = np.asarray(prev_real_production.get(agent_key, sched), dtype=np.float32)
                imb = real_prod - sched
                prev_schedule[agent_key] = sched
                prev_imbalance[agent_key] = imb
                # rough imbalance-cost approximation = bal_prices * imbalance (single-price)
                prev_imbalance_cost[agent_key] = (prev_bal * imb).astype(np.float32)

            # Build frozen observation for each RL agent on this benchmark day.
            for agent_key in self.rl_agent_keys:
                agent = self.agents.agents[agent_key]
                market_context = {
                    "prev_da_prices": np.asarray(prev_spot, dtype=np.float32),
                    "prev_balancing_prices": np.asarray(prev_bal, dtype=np.float32),
                    "prev_schedule": prev_schedule[agent_key],
                    "prev_imbalance": prev_imbalance[agent_key],
                    "prev_imbalance_cost": prev_imbalance_cost[agent_key],
                    "prev_forecast_uncertainty": prev_uncertainty[agent_key],
                }
                obs = agent.build_observation(self.data, target_d, market_context)
                self.frozen_obs[(agent_key, target_d)] = obs

            # Reference (multiplier=1.0) revenue per RL agent for this day.
            # Used as the dashed baseline in the plot.
            for agent_key in self.rl_agent_keys:
                agent = self.agents.agents[agent_key]
                obs = self.frozen_obs[(agent_key, target_d)]
                # multiplier = 1.0 → pick the action_idx whose multiplier is closest to 1.0
                ref_idx = int(np.argmin(np.abs(agent.action_multipliers - 1.0)))
                ref_actions = np.full(96, ref_idx, dtype=np.int64)
                rev_info = self._revenue_for_agent_actions(
                    target_d, agent_key, obs, ref_actions
                )
                self.reference_revenue[(agent_key, target_d)] = rev_info["revenue"]

    # ------------------------------------------------------ bid construction

    def _wind_bid_from_quantities(self, quantities):
        bids = {}
        for t in range(96):
            bids[t] = {-5000: 0, 0: float(quantities[t])}
        return bids

    def _wind_bid_forecast_times_one(self, agent, daystring):
        """Bid = (biased forecast) × installed_capacity / zone_capacity (multiplier=1.0)."""
        forecast_avg = np.asarray(
            self.data.wind_data["forecast"][agent.forecast_zone][daystring]["avg"],
            dtype=np.float32,
        ) * getattr(agent, "forecast_bias_factor", 1.0)
        cap = self.data.wind_data["zone_capacity"][agent.forecast_zone]
        qty = np.clip(forecast_avg / cap, 0.0, 1.0) * agent.installed_capacity
        return self._wind_bid_from_quantities(qty)

    def _build_bidding_curves_baseline(self, daystring):
        """Bid curves where every wind agent uses multiplier=1.0 and other
        agents use their normal create_bidding_curve. No RL side effects.
        """
        curves = {}
        for agent_key, agent in self.agents.agents.items():
            if getattr(agent, "agent_type", "producer") == "producer" and \
               agent.__class__.__name__ == "WindAgent":
                curves[agent_key] = self._wind_bid_forecast_times_one(agent, daystring)
            else:
                # hydro / consumer — deterministic, no RL bookkeeping
                curves[agent_key] = agent.create_bidding_curve(
                    self.data, daystring, real_time_values=False, market_context=None,
                )
        return curves

    def _build_bidding_curves_for_eval(self, eval_agent_key, eval_quantities, daystring):
        """Like _build_bidding_curves_baseline but the eval agent's bid is
        replaced by eval_quantities. Opponent_mode determines how other RL
        agents bid.
        """
        curves = {}
        for agent_key, agent in self.agents.agents.items():
            if agent_key == eval_agent_key:
                curves[agent_key] = self._wind_bid_from_quantities(eval_quantities)
                continue

            if agent.__class__.__name__ == "WindAgent":
                if getattr(agent, "learning", False) and self.opponent_mode == "current":
                    # other RL agents play their CURRENT greedy policy
                    other_obs = self.frozen_obs.get((agent_key, daystring))
                    if other_obs is None:
                        # day wasn't pre-frozen for this agent (shouldn't happen)
                        curves[agent_key] = self._wind_bid_forecast_times_one(agent, daystring)
                    else:
                        idx = agent.select_actions_deterministic(other_obs)
                        qty = agent.actions_to_quantities(other_obs, idx)
                        curves[agent_key] = self._wind_bid_from_quantities(qty)
                else:
                    curves[agent_key] = self._wind_bid_forecast_times_one(agent, daystring)
            else:
                curves[agent_key] = agent.create_bidding_curve(
                    self.data, daystring, real_time_values=False, market_context=None,
                )
        return curves

    def _collect_hydro_demand_bids(self, daystring):
        """Pull hydro demand-side bids without going through the Agents
        wrapper (which mutates `agents._hydro_demand_bids`)."""
        out = {}
        for agent_key, agent in self.agents.agents.items():
            if hasattr(agent, "create_demand_bids"):
                dem = agent.create_demand_bids(self.data, daystring)
                if dem is not None:
                    out[agent_key] = dem
        return out

    # --------------------------------------------------------- market clearing

    def _form_balancing_prices_for(self, daystring, da_results):
        """Same logic as Run._form_balancing_prices but cached: real_results
        is computed once per benchmark day since it doesn't depend on bids.
        """
        if daystring not in self._real_results_cache:
            real_curves = self.agents.create_bidding_curves(
                self.data, daystring, real_time_values=True,
            )
            self._real_results_cache[daystring] = self.run._clear_da_market(
                real_curves, daystring,
                real_time_values=True,
                write_schedules=False,
            )
        real_results = self._real_results_cache[daystring]

        system_imbalance = np.zeros(96, dtype=np.float32)
        for agent_key, agent in self.agents.agents.items():
            if getattr(agent, "agent_type", "producer") != "producer":
                continue
            real_prod = real_results["dispatch"].get(agent_key, np.zeros(96))
            da_sched = da_results["dispatch"].get(agent_key, np.zeros(96))
            system_imbalance += np.asarray(real_prod) - np.asarray(da_sched)

        return {
            "balancing_prices": real_results["spot_prices"],
            "real_production": real_results["dispatch"],
            "system_imbalance": system_imbalance,
        }

    def _revenue_for_agent_actions(self, daystring, eval_agent_key, obs, action_idx):
        """Compute DA + balancing revenue for `eval_agent_key` on `daystring`
        using `action_idx` (shape (96,)) under the current opponent policies.
        No agent state mutated.
        """
        agent = self.agents.agents[eval_agent_key]
        quantities = agent.actions_to_quantities(obs, action_idx)
        curves = self._build_bidding_curves_for_eval(eval_agent_key, quantities, daystring)
        extra_demand_bids = self._collect_hydro_demand_bids(daystring)

        da_results = self.run._clear_da_market(
            curves, daystring,
            extra_demand_bids=extra_demand_bids,
            write_schedules=False,
        )
        bal_results = self._form_balancing_prices_for(daystring, da_results)

        spot = np.asarray(da_results["spot_prices"], dtype=np.float64)
        bal_prices = np.asarray(bal_results["balancing_prices"], dtype=np.float64)
        sys_imb = np.asarray(bal_results["system_imbalance"], dtype=np.float64)

        agent_dispatch = np.asarray(da_results["dispatch"].get(eval_agent_key, np.zeros(96)),
                                    dtype=np.float64)
        agent_real_prod = np.asarray(bal_results["real_production"].get(eval_agent_key,
                                                                        agent_dispatch),
                                     dtype=np.float64)
        imbalance = agent_real_prod - agent_dispatch

        da_revenue_per_t = spot * agent_dispatch
        bal_revenue_per_t = self.agents._settle_imbalance(
            agent, daystring, imbalance, bal_prices, spot,
            self.settlement_mode, self.penalty_multiplier, sys_imb,
        )
        da_total = float(np.sum(da_revenue_per_t))
        bal_total = float(np.sum(bal_revenue_per_t))
        mean_multiplier = float(np.mean(agent.action_multipliers[action_idx]))
        mean_action_index = float(np.mean(action_idx))
        return {
            "revenue": da_total + bal_total,
            "da_revenue": da_total,
            "balancing_revenue": bal_total,
            "mean_multiplier": mean_multiplier,
            "mean_action_index": mean_action_index,
        }

    # ------------------------------------------------------------ evaluation

    def evaluate(self, update_index):
        if not self.enabled or not self.days:
            return

        # Reproducible sampling: same seed per update_index across runs.
        torch_rng_state = torch.random.get_rng_state()
        np_rng_state = np.random.get_state()
        seed = self.seed + int(update_index)
        torch.manual_seed(seed)
        np.random.seed(seed)
        try:
            for agent_key in self.rl_agent_keys:
                agent = self.agents.agents[agent_key]
                for bday in self.days:
                    target_d = bday["daystring"]
                    obs = self.frozen_obs[(agent_key, target_d)]

                    # Greedy clearing
                    greedy_idx = agent.select_actions_deterministic(obs)
                    greedy = self._revenue_for_agent_actions(target_d, agent_key, obs, greedy_idx)

                    # Sampled clearings
                    if self.n_samples > 0:
                        samples = agent.select_actions_sampled(obs, n_samples=self.n_samples)
                        sampled_revs = np.empty(self.n_samples, dtype=np.float64)
                        for i in range(self.n_samples):
                            sampled_revs[i] = self._revenue_for_agent_actions(
                                target_d, agent_key, obs, samples[i]
                            )["revenue"]
                        sampled_mean = float(np.mean(sampled_revs))
                        sampled_std = float(np.std(sampled_revs))
                    else:
                        sampled_mean = float("nan")
                        sampled_std = float("nan")

                    agent.training_history["benchmarks"].append({
                        "update_index": int(update_index),
                        "training_days_completed": int(agent.days_trained),
                        "day_label": bday["label"],
                        "daystring": target_d,
                        "capacity_factor": float(bday["cf"]),
                        "greedy_revenue": float(greedy["revenue"]),
                        "greedy_da_revenue": float(greedy["da_revenue"]),
                        "greedy_balancing_revenue": float(greedy["balancing_revenue"]),
                        "greedy_mean_multiplier": float(greedy["mean_multiplier"]),
                        "greedy_mean_action_index": float(greedy["mean_action_index"]),
                        "sampled_revenue_mean": sampled_mean,
                        "sampled_revenue_std": sampled_std,
                        "n_samples": int(self.n_samples),
                        "reference_revenue": float(self.reference_revenue[(agent_key, target_d)]),
                    })
        finally:
            torch.random.set_rng_state(torch_rng_state)
            np.random.set_state(np_rng_state)
            self._evaluations_done += 1

    def next_update_index(self):
        return self._evaluations_done
