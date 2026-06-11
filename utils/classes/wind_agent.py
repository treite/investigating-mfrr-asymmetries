import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical
from scipy.ndimage import gaussian_filter
from utils.rl.ppo_models import ActorCriticDiscrete96, ActorCriticPerSlot, RolloutBuffer



class WindAgent:
    def __init__(self, config: dict, global_config: dict = None):
        self.config = config
        self.global_config = global_config
        self.agent_type = "producer"
        self.name = self.config.get("name", "Wind Agent")
        # Strategy can be set via 'initial_strategy' (takes precedence) or 'strategy'
        self.strategy = self.config.get("initial_strategy", self.config.get("strategy", "fixed"))
        self.learning = (self.strategy == "reinforcement_learning")
        self.installed_capacity = self.config.get("installed_capacity", 0)
        # Forecasts are read from this zone; actual production settles against price_zone.
        # Set forecast_zone != price_zone to simulate an agent with the wrong forecast.
        self.forecast_zone = self.config.get("forecast_zone", self.config["price_zone"])
        # Multiplicative bias applied to the agent's observed forecast (post bias-correction).
        # 1.0 = unbiased; >1.0 = systematically over-forecasts; <1.0 = systematically under-forecasts.
        self.forecast_bias_factor = float(self.config.get("forecast_bias_factor", 1.0))

        # Schedules and revenues
        self.DA_schedule = {}
        self.balancing_schedule = {}
        self.DA_revenue = {}
        self.balancing_revenue = {}
        self.forecast_uncertainty = {}

        # Learning and experience
        if self.strategy == "adaptive":
            self.experience_bank = {
                0: [],  # 0-10% forecast
                1: [],  # 10-20% forecast
                2: [],  # 20-30% forecast
                3: [],  # 30-40% forecast
                4: [],  # 40-50% forecast
                5: [],  # 50-60% forecast
                6: [],  # 60-70% forecast
                7: [],  # 70-80% forecast
                8: [],  # 80-90% forecast
                9: [],  # 90-100% forecast
            }
        elif self.strategy == "grid":
            exp_grid = np.zeros((50, 50))
            avg_grid = np.zeros((50, 50))
            self.grid_smoothing_sigma = self.config.get("grid_smoothing_sigma", 1.0)
            smoothed_avg_grid = gaussian_filter(avg_grid, sigma=self.grid_smoothing_sigma)
            self.experience_bank = (exp_grid, avg_grid, smoothed_avg_grid)
        
        elif self.strategy == "reinforcement_learning":
            self.device = self.config.get("device", self._get_best_device())

            print("PyTorch version:", torch.__version__)
            print("MPS built:", torch.backends.mps.is_built())
            print("MPS available:", torch.backends.mps.is_available())
            print("Selected device:", self.device)


            # finite set of bid multipliers
            self.action_multipliers = np.array(
                self.config.get("action_multipliers", [0.90, 0.97, 1.00, 1.03, 1.10]),
                dtype=np.float32
            )
            self.n_actions = len(self.action_multipliers)
            self.initial_action_index = self.config.get("initial_action_index", None)
            # Number of initial days during which initial_action_index is forced.
            # Default 1 preserves the historic "day-0 only" behaviour when
            # initial_action_index is set; transitions during warmup are still
            # recorded so PPO can learn from the forced experience.
            self.warmup_days = int(self.config.get("warmup_days", 1))
            self.days_elapsed = 0  # Track days for initial action bias

            # observation features per interval:
            # 6: forecast_fraction, prev_forecast_uncertainty, prev_DA_price, prev_BAL_price, prev_schedule, prev_imbalance
            # 7: + prev_imbalance_cost (NOK revenue from yesterday's imbalance settlement)
            self.n_features = self.config.get("n_features", 6)

            # Optional RL-only shaping: penalise absolute imbalance (MWh) in reward signal.
            # Does not change wallet revenue — purely a learning signal to accelerate convergence.
            # Set to 0.0 (default) to preserve existing reward formulation.
            self.imbalance_penalty_coef = float(self.config.get("imbalance_penalty_coef", 0.0))

            # Softmax temperature applied to the policy logits in BOTH sampling
            # and evaluation paths. >1.0 flattens (more exploration), <1.0
            # sharpens. Default 1.0 = no behaviour change.
            self.logit_temperature = float(self.config.get("logit_temperature", 1.0))

            # Per-slot mode: each (day, slot) is an independent PPO sample. Fixes the
            # credit-assignment problem where 96 slots used to share one scalar reward.
            self.per_slot_sample = bool(self.config.get("per_slot_sample", False))

            if self.per_slot_sample:
                self.model = ActorCriticPerSlot(
                    n_features=self.n_features,
                    n_actions=self.n_actions,
                    hidden_dim=self.config.get("hidden_dim", 128),
                    logit_temperature=self.logit_temperature,
                ).to(self.device)
            else:
                self.model = ActorCriticDiscrete96(
                    n_features=self.n_features,
                    n_actions=self.n_actions,
                    hidden_dim=self.config.get("hidden_dim", 256),
                    logit_temperature=self.logit_temperature,
                ).to(self.device)

            self.optimizer = optim.Adam(
                self.model.parameters(),
                lr=self.config.get("learning_rate", 3e-4)
            )

            self.gamma = self.config.get("gamma", 0.99)
            self.lam = self.config.get("gae_lambda", 0.95)
            self.clip_eps = self.config.get("clip_eps", 0.2)
            self.value_coef = self.config.get("value_coef", 0.5)
            
            # Entropy coefficient with optional decay schedule
            self.entropy_coef_start = self.config.get("entropy_coef_start", self.config.get("entropy_coef", 0.01))
            self.entropy_coef_end = self.config.get("entropy_coef_end", 0.01)
            self.entropy_decay_days = self.config.get("entropy_decay_days", 1000)
            self.entropy_coef = self.entropy_coef_start
            self.days_trained = 0
            
            self.ppo_epochs = self.config.get("ppo_epochs", 10)
            self.batch_size = self.config.get("batch_size", 32)
            self.max_grad_norm = self.config.get("max_grad_norm", 0.5)

            # Normalize rewards to roughly unit scale so the value function is trainable.
            # Default: a fully-dispatched day at price_scale prices ≈ 1.0 after normalization.
            price_scale = self.config.get("price_scale", 100.0)
            self.reward_scale = float(self.config.get(
                "reward_scale",
                max(self.installed_capacity * price_scale * 24, 1.0)
            ))

            self.buffer = RolloutBuffer()

            # temporary storage of the day's decision until reward is known
            self.pending_obs = {}
            self.pending_actions = {}
            self.pending_log_probs = {}
            self.pending_values = {}

            self.training_history = {
                "daily": [],
                "updates": [],
                "benchmarks": []
            }

        self.strategy_logs = {}



    def create_bidding_curve(self, data, daystring, real_time_values=False, market_context=None):
        """ For each day, the wind agent delivers a bidding curve for each time step. Its bidding curve will be a step function,
        where the delivered energy jumps up to a set quantity at price zero. The quantity is determined by the _determine_quantity function.
        """
        bids = {}

        # if we need to create bidding curves based on the acutal realized production.
        if real_time_values:
            for time_slot in range(96):
                quantity = self._determine_quantity(data, daystring, time_slot, real_time_values=True)
                bid = {
                    -5000: 0,
                    0: quantity,
                }
                bids[time_slot] = bid
            return bids
        
        # special handlign for reinforcement learning strategy.
        if self.strategy == "reinforcement_learning":
            obs = self.build_observation(data, daystring, market_context)   # makes the state
            action_idx, log_prob, value = self.select_actions(obs)          # select action index based on state
            quantities = self.actions_to_quantities(obs, action_idx)        # convert action index to quantities

            # store day-level decision info for PPO
            self.pending_obs[daystring] = obs                               # store the observation for the day
            self.pending_actions[daystring] = action_idx                    # store the action indices for the day
            self.pending_log_probs[daystring] = log_prob                    # store the log probabilities of the actions for the day
            self.pending_values[daystring] = value                          # store the value estimates for the day

            # optional logging for diagnostics
            self.strategy_logs[daystring] = list(action_idx)

            for time_slot in range(96):
                quantity = float(quantities[time_slot])
                bid = {
                    -5000: 0,
                    0: quantity,
                }
                bids[time_slot] = bid

            return bids
        

        if not real_time_values:
            self.strategy_logs[daystring] = []

        for time_slot in range(96):
            quantity = self._determine_quantity(data, daystring, time_slot, real_time_values=False)
            bid = {
                -5000: 0,
                0: quantity,
            }
            bids[time_slot] = bid

        return bids



    def build_observation(self, data, daystring, market_context):
        market_context = market_context or {}
        max_wind = data.wind_data["zone_capacity"][self.forecast_zone]

        # forecast as fraction of forecast_zone capacity (may differ from price_zone).
        # The agent's observed forecast may also be scaled by forecast_bias_factor
        # to simulate a systematically biased forecast source.
        forecast_avg = np.array(
            data.wind_data["forecast"][self.forecast_zone][daystring]["avg"],
            dtype=np.float32
        ) * self.forecast_bias_factor
        forecast_fraction = forecast_avg / max_wind

        prev_da_prices = np.asarray(
            market_context.get("prev_da_prices", np.zeros(96)),
            dtype=np.float32
        )

        prev_bal_prices = np.asarray(
            market_context.get("prev_balancing_prices", np.zeros(96)),
            dtype=np.float32
        )

        prev_schedule = np.asarray(
            market_context.get("prev_schedule", np.zeros(96)),
            dtype=np.float32
        ) / max(self.installed_capacity, 1e-6)

        prev_imbalance = np.asarray(
            market_context.get("prev_imbalance", np.zeros(96)),
            dtype=np.float32
        ) / max(self.installed_capacity, 1e-6)

        prev_forecast_uncertainty = np.asarray(
                market_context.get("prev_forecast_uncertainty", np.zeros(96)),
                dtype=np.float32
        )

        # optional price normalization
        price_scale = self.config.get("price_scale", 100.0)
        prev_da_prices = prev_da_prices / price_scale
        prev_bal_prices = prev_bal_prices / price_scale

        features = [
            forecast_fraction,
            prev_forecast_uncertainty,
            prev_da_prices,
            prev_bal_prices,
            prev_schedule,
            prev_imbalance,
        ]

        # 7th feature: previous imbalance settlement cost normalised by capacity * price_scale.
        # Gives the policy a direct NOK-denominated signal of yesterday's imbalance cost
        # (not just the MW deviation), so it learns the economic consequence of forecast errors.
        if self.n_features >= 7:
            prev_imbalance_cost = np.asarray(
                market_context.get("prev_imbalance_cost", np.zeros(96)),
                dtype=np.float32
            ) / max(self.installed_capacity * price_scale, 1e-6)
            features.append(prev_imbalance_cost)

        obs = np.stack(features, axis=-1).astype(np.float32)

        return obs
    
    
    def select_actions(self, obs):
        # During the warmup window, force initial_action_index for every slot.
        # We still compute log_prob of the FORCED action (not of a freshly
        # sampled action) so PPO's importance-sampling ratio stays valid when
        # this transition is later evaluated by the same policy.
        if self.per_slot_sample:
            # Per-slot mode: obs is (96, n_features); pass it as a batch of 96 slot
            # samples. Returns per-slot arrays for log_prob and value so each slot
            # becomes its own PPO transition downstream.
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)

            if self.initial_action_index is not None and self.days_elapsed < self.warmup_days:
                forced = torch.full(
                    (96,), int(self.initial_action_index),
                    dtype=torch.long, device=self.device,
                )
                with torch.no_grad():
                    logits, value = self.model.get_logits_and_value(obs_tensor)
                    dist = Categorical(logits=logits / self.model.logit_temperature)
                    log_prob = dist.log_prob(forced)
                action_idx = forced.cpu().numpy().astype(np.int64)
                return (action_idx,
                        log_prob.cpu().numpy().astype(np.float32),
                        value.cpu().numpy().astype(np.float32))

            with torch.no_grad():
                actions, log_prob, value = self.model.act(obs_tensor)
            return (actions.cpu().numpy().astype(np.int64),
                    log_prob.cpu().numpy().astype(np.float32),
                    value.cpu().numpy().astype(np.float32))

        # Legacy path: day-as-sample, scalar log_prob/value averaged over slots.
        if self.initial_action_index is not None and self.days_elapsed < self.warmup_days:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            forced = torch.full(
                (1, 96), int(self.initial_action_index),
                dtype=torch.long, device=self.device,
            )
            with torch.no_grad():
                logits, value = self.model.get_logits_and_value(obs_tensor)
                dist = Categorical(logits=logits / self.model.logit_temperature)
                log_prob = dist.log_prob(forced).mean(dim=-1)
            action_idx = forced.squeeze(0).cpu().numpy().astype(np.int64)
            return action_idx, float(log_prob.item()), float(value.item())

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            actions, log_prob, value = self.model.act(obs_tensor)

        action_idx = actions.squeeze(0).cpu().numpy().astype(np.int64)
        log_prob = float(log_prob.item())
        value = float(value.item())

        return action_idx, log_prob, value
    
    def select_actions_deterministic(self, obs):
        """Greedy (argmax) action selection. Side-effect-free.

        Used by Benchmark — never touches pending_*, training_history, or any
        learning bookkeeping. Returns only the (96,) action index array.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                if self.per_slot_sample:
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
                    logits, _ = self.model.get_logits_and_value(obs_tensor)
                    action_idx = logits.argmax(dim=-1).cpu().numpy().astype(np.int64)
                else:
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    logits, _ = self.model.get_logits_and_value(obs_tensor)
                    action_idx = logits.argmax(dim=-1).squeeze(0).cpu().numpy().astype(np.int64)
        finally:
            if was_training:
                self.model.train()
        return action_idx

    def select_actions_sampled(self, obs, n_samples=1):
        """Sample n_samples action sequences from the current policy. Side-effect-free.

        Returns array shape (n_samples, 96). Used by Benchmark for the
        sampled-mean band around the greedy curve.
        """
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                if self.per_slot_sample:
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device)
                    logits, _ = self.model.get_logits_and_value(obs_tensor)
                    dist = Categorical(logits=logits)
                    samples = dist.sample(sample_shape=(n_samples,))  # (n_samples, 96)
                    samples = samples.cpu().numpy().astype(np.int64)
                else:
                    obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    logits, _ = self.model.get_logits_and_value(obs_tensor)
                    dist = Categorical(logits=logits)
                    samples = dist.sample(sample_shape=(n_samples,))  # (n_samples, 1, 96)
                    samples = samples.squeeze(1).cpu().numpy().astype(np.int64)
        finally:
            if was_training:
                self.model.train()
        return samples

    def actions_to_quantities(self, obs, action_idx):
        # first feature in obs is forecast_fraction
        forecast_fraction = obs[:, 0]  # shape (96,)
        multipliers = self.action_multipliers[action_idx]

        quantities = forecast_fraction * self.installed_capacity * multipliers
        quantities = np.clip(quantities, 0.0, self.installed_capacity)

        return quantities.astype(np.float32)
    
    def store_transition(self, daystring, done=False):
        if self.strategy != "reinforcement_learning":
            return

        if daystring not in self.pending_obs:
            return

        obs = self.pending_obs[daystring]
        actions = self.pending_actions[daystring]
        price_scale = self.config.get("price_scale", 100.0)

        da_per_slot = np.asarray(self.DA_revenue[daystring], dtype=np.float32)
        bal_per_slot = np.asarray(self.balancing_revenue[daystring], dtype=np.float32)
        total_per_slot = da_per_slot + bal_per_slot

        da_revenue = float(da_per_slot.sum())
        bal_revenue = float(bal_per_slot.sum())
        total_revenue = da_revenue + bal_revenue

        if self.per_slot_sample:
            # Per-slot reward: normalize each slot's revenue by a slot-INDEPENDENT
            # constant (cap * 0.25 MWh * price_scale NOK/MWh). Earlier we divided by
            # forecast_fraction * cap * 0.25 — but that amplified calm-slot rewards
            # ~16x relative to windy slots, biasing PPO toward "bid nothing" policies
            # whose marginal NOK on calm slots dominated the gradient. The slot-
            # independent denominator keeps each NOK of revenue worth the same reward.
            per_slot_mwh = float(self.installed_capacity) * 0.25

            shaped_per_slot = total_per_slot.copy()
            if self.imbalance_penalty_coef > 0.0 and daystring in self.balancing_schedule:
                imbalance_mwh = np.abs(np.asarray(self.balancing_schedule[daystring], dtype=np.float32)) * 0.25
                shaped_per_slot -= self.imbalance_penalty_coef * price_scale * imbalance_mwh

            rewards = shaped_per_slot / (per_slot_mwh * price_scale)

            log_probs = np.asarray(self.pending_log_probs[daystring], dtype=np.float32)
            values = np.asarray(self.pending_values[daystring], dtype=np.float32)

            # Each (day, slot) is an independent single-step bandit decision, so done=True
            # everywhere collapses GAE to advantage = reward - value.
            for s in range(96):
                self.buffer.add(
                    obs=obs[s],
                    action=int(actions[s]),
                    reward=float(rewards[s]),
                    done=True,
                    log_prob=float(log_probs[s]),
                    value=float(values[s]),
                )

            mean_value = float(values.mean())
            mean_log_prob = float(log_probs.mean())
        else:
            # Legacy day-as-sample path (kept for backward-compat with older YAMLs).
            forecast_fraction = obs[:, 0]
            available_mwh = float(np.sum(forecast_fraction)) * self.installed_capacity * 0.25
            available_mwh = max(available_mwh, self.installed_capacity * 0.05 * 24)

            shaped_revenue = total_revenue
            if self.imbalance_penalty_coef > 0.0 and daystring in self.balancing_schedule:
                imbalance_mwh = float(np.sum(np.abs(self.balancing_schedule[daystring]))) * 0.25
                shaped_revenue -= self.imbalance_penalty_coef * price_scale * imbalance_mwh

            reward = shaped_revenue / (available_mwh * price_scale)

            self.buffer.add(
                obs=obs,
                action=actions,
                reward=reward,
                done=done,
                log_prob=self.pending_log_probs[daystring],
                value=self.pending_values[daystring],
            )

            mean_value = float(self.pending_values[daystring])
            mean_log_prob = float(self.pending_log_probs[daystring])

        mean_action_index = float(np.mean(actions))
        mean_multiplier = float(np.mean(self.action_multipliers[actions]))

        self.training_history["daily"].append({
            "day": daystring,
            "reward": total_revenue,  # raw NOK for logging
            "da_revenue": da_revenue,
            "balancing_revenue": bal_revenue,
            "mean_action_index": mean_action_index,
            "mean_multiplier": mean_multiplier,
            "value_estimate": mean_value,
            "log_prob": mean_log_prob,
        })

        # clear temporary storage for this day
        self.pending_obs.pop(daystring, None)
        self.pending_actions.pop(daystring, None)
        self.pending_log_probs.pop(daystring, None)
        self.pending_values.pop(daystring, None)

        # Increment training day counters for entropy decay and initial action tracking
        self.days_trained += 1
        self.days_elapsed += 1

    
    
    def update_policy(self, last_value=0.0):
        if self.strategy != "reinforcement_learning":
            return

        if len(self.buffer.rewards) == 0:
            return

        obs = np.array(self.buffer.obs, dtype=np.float32)
        actions = np.array(self.buffer.actions, dtype=np.int64)
        rewards = np.array(self.buffer.rewards, dtype=np.float32)
        dones = np.array(self.buffer.dones, dtype=np.float32)
        old_log_probs = np.array(self.buffer.log_probs, dtype=np.float32)
        values = np.array(self.buffer.values, dtype=np.float32)

        
        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            last_value=last_value,
            gamma=self.gamma,
            lam=self.lam
        )

        # Calculate current entropy coefficient with decay schedule
        progress = min(self.days_trained / max(self.entropy_decay_days, 1), 1.0)
        current_entropy_coef = self.entropy_coef_start + (self.entropy_coef_end - self.entropy_coef_start) * progress

        metrics = ppo_update(
            model=self.model,
            optimizer=self.optimizer,
            obs=obs,
            actions=actions,
            old_log_probs=old_log_probs,
            returns=returns,
            advantages=advantages,
            clip_eps=self.clip_eps,
            value_coef=self.value_coef,
            entropy_coef=current_entropy_coef,
            n_epochs=self.ppo_epochs,
            batch_size=self.batch_size,
            max_grad_norm=self.max_grad_norm,
            device=self.device
        )

        self.training_history["updates"].append({
            "update_index": len(self.training_history["updates"]),
            "n_transitions": len(rewards),
            "mean_reward_in_buffer": float(np.mean(rewards)),
            "policy_loss": metrics["policy_loss"],
            "value_loss": metrics["value_loss"],
            "entropy": metrics["entropy"],
            "clip_fraction": metrics["clip_fraction"],
            "approx_kl": metrics["approx_kl"],
            "explained_variance": metrics["explained_variance"],
        })

        self.buffer.clear()


    
    def _resolve_strategy_number(self, daystring):
        """Return the fixed-strategy multiplier for a given day.

        If a `strategy_schedule` is configured (list of [day_index, multiplier]
        pairs), the multiplier whose threshold is the latest one not exceeding
        the current day index is used — enabling step changes mid-simulation.
        Otherwise the static `strategy_number` is returned.
        """
        schedule = self.config.get("strategy_schedule", None)
        if not schedule:
            return self.config["strategy_number"]

        from datetime import date
        start_day = self.global_config["data"]["time"]["start_day"]
        day_index = (date.fromisoformat(daystring) - date.fromisoformat(start_day)).days

        current = schedule[0][1]
        for threshold, multiplier in schedule:
            if day_index >= threshold:
                current = multiplier
            else:
                break
        return current

    def _determine_quantity(self, data, daystring, time_slot, real_time_values=False):
        """ This function determines the quantity the wind agent bids to the market.
        """
        price_zone = self.config["price_zone"]

        # In the case where real_time_values is true, we instead use the realized production
        # from price_zone (always the true physical zone — ignores forecast_zone).
        if real_time_values:
            wind_realized = data.wind_data["actual"][price_zone][daystring][time_slot]
            max_wind_actual = data.wind_data["zone_capacity"][price_zone]
            return self.installed_capacity * (wind_realized / max_wind_actual)

        # DA bidding: read forecast from forecast_zone (may be wrong zone for bad-forecast agents).
        # forecast_bias_factor scales the observed forecast (e.g. 1.2 = +20% over-forecast).
        wind_forecast_avg = (
            data.wind_data["forecast"][self.forecast_zone][daystring]["avg"][time_slot]
            * self.forecast_bias_factor
        )
        max_wind = data.wind_data["zone_capacity"][self.forecast_zone]

        # Determine expected production based on forecast and installed capacity
        expected_production = wind_forecast_avg / max_wind

        # Apply chosen strategy
        if self.strategy == "fixed":
            strategy_number = self._resolve_strategy_number(daystring)
            experience_index = int(expected_production // 0.10)
            self.strategy_logs[daystring].append((strategy_number, experience_index))
            return expected_production * self.installed_capacity * strategy_number
        elif self.strategy == "adaptive":
            return self._adaptive_strategy(expected_production, daystring)
        elif self.strategy == "grid":
            return self._grid_strategy(expected_production, daystring)
        else:
            experience_index = int(expected_production // 0.10)
            self.strategy_logs[daystring].append((0.5, experience_index))
            return self.installed_capacity * 0.5
        
    def _adaptive_strategy(self, expected_production, daystring, max_strategy = 2):
        # determine how much prior data we can go from
        experience_index = int(expected_production // 0.10)
        exploration_rate = min(1 - min(1, (len(self.experience_bank[experience_index]) / self.global_config["strategies"]["adaptive"]["experience_number"])), self.global_config["strategies"]["adaptive"]["min_exploration_rate"]) if len(self.experience_bank[experience_index]) > 0 else 1.0

        # get a random suggestion and an experience-based suggestion
        random_strategy_suggestion = np.round(np.random.uniform(0, max_strategy), 1)
        
        history = []
        for profit, strategy in self.experience_bank[experience_index]:
            history.append((profit, strategy))
        if len(history) == 0: # return early if there is no experience yet
            self.strategy_logs[daystring].append((random_strategy_suggestion, experience_index))
            return min(random_strategy_suggestion * expected_production * self.installed_capacity, self.installed_capacity)
        
        profits = np.array([float(p) for p, _ in history], dtype=float)
        lowest_profit = profits.min()
        if lowest_profit < 0:
            profits = profits - lowest_profit + 1e-6
        strategies = np.array([float(s) for _, s in history], dtype=float)
        total = profits.sum()
        probabilities = profits / total
        index_strategy = np.random.choice(len(history), p = probabilities)
        experience_strategy_suggestion = strategies[index_strategy]

        # Choose between the two suggestions based on the exploration rate
        if np.random.rand() < exploration_rate:
            self.strategy_logs[daystring].append((random_strategy_suggestion, experience_index))
            return min(random_strategy_suggestion * expected_production * self.installed_capacity, self.installed_capacity)
        else:
            self.strategy_logs[daystring].append((experience_strategy_suggestion, experience_index))
            return min(experience_strategy_suggestion * expected_production * self.installed_capacity, self.installed_capacity)

    def _grid_strategy(self, expected_production, daystring, max_strategy = 2):
        # determine how much prior data we can go from
        expected_production = max(0.0, min(1.0, expected_production))
        experience_index = int(expected_production // (1.0/50))
        exploration_rate = 0.05

        ### get a random suggestion and an experience-based suggestion

        ## random suggestion
        random_strategy_suggestion = np.round(np.random.uniform(0, max_strategy), 2)
        
        ## experience-based suggestion
        exp_grid, avg_grid, smoothed_avg_grid = self.experience_bank

        # get experience from specific wind forecast bin
        experience_suggestion = smoothed_avg_grid[experience_index]
        weights = experience_suggestion - experience_suggestion.min() + 1e-6
        probabilities = weights / weights.sum()
        strategy_index = np.random.choice(len(experience_suggestion), p = probabilities)
        experience_strategy_suggestion =((strategy_index+1) / 50 )* max_strategy

        # Choose between the two suggestions based on the exploration rate
        if np.random.rand() < exploration_rate:
            self.strategy_logs[daystring].append((random_strategy_suggestion, experience_index))
            return min(random_strategy_suggestion * expected_production * self.installed_capacity, self.installed_capacity)
        else:
            self.strategy_logs[daystring].append((experience_strategy_suggestion, experience_index))
            return min(experience_strategy_suggestion * expected_production * self.installed_capacity, self.installed_capacity)


    def __getattr__(self, name):
        # Backward-compatibility for pickled objects that predate forecast_zone.
        if name == "forecast_zone":
            return self.config.get("forecast_zone", self.config["price_zone"])
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def _get_best_device(self):
        import torch
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        return "cpu"
    
    def estimate_value(self, obs):
        if self.strategy != "reinforcement_learning":
            return 0.0

        # In per-slot mode every transition is stored with done=True, so GAE
        # never bootstraps off last_value — returning 0.0 is correct and avoids
        # a shape mismatch (the per-slot model would emit 96 values, not 1).
        if self.per_slot_sample:
            return 0.0

        obs_tensor = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            _, value = self.model.get_logits_and_value(obs_tensor)

        return float(value.item())

    def compute_and_store_forecast_uncertainty(self, data, daystring):
        """
        Compute forecast uncertainty for a given day based on ensemble spread
        and store it in the forecast_uncertainty dictionary.
        """
        max_wind = data.wind_data["zone_capacity"][self.forecast_zone]

        # Get the forecast for this day (from forecast_zone, which may differ from price_zone)
        if daystring not in data.wind_data["forecast"][self.forecast_zone]:
            self.forecast_uncertainty[daystring] = np.zeros(96, dtype=np.float32)
            return

        forecast_bin = data.wind_data["forecast"][self.forecast_zone][daystring]
        
        # Extract ensemble members and average
        ensembles = forecast_bin.get("ensembles", {})
        
        if not ensembles:
            self.forecast_uncertainty[daystring] = np.zeros(96, dtype=np.float32)
            return
        
        # Collect ensemble members into array. Apply forecast_bias_factor to each
        # member so the spread (and resulting uncertainty signal) scales with the bias.
        members = []
        for i in range(1, 52):  # 51 ensemble members
            key_str = f"{i:02d}"  # "01", "02", etc.
            if key_str in ensembles:
                members.append(np.asarray(ensembles[key_str], dtype=float) * self.forecast_bias_factor)
            elif i in ensembles:
                members.append(np.asarray(ensembles[i], dtype=float) * self.forecast_bias_factor)
        
        if not members:
            self.forecast_uncertainty[daystring] = np.zeros(96, dtype=np.float32)
            return
        
        E = np.stack(members, axis=0)  # shape (51, 96)
        
        # Standard deviation across ensemble members at each lead time
        sigma = np.std(E, axis=0, ddof=0)
        
        # Expected std for Uniform(0, max_wind)
        if max_wind <= 0:
            # If max_wind is invalid, assume no uncertainty
            certainty = np.ones(96, dtype=np.float32)
        else:
            sigma_uniform = max_wind / np.sqrt(12)
            
            # Certainty mapping: 1 at sigma=0, ~0 at sigma=sigma_uniform, clamp to [0, 1]
            certainty = 1.0 - (sigma / sigma_uniform)
            certainty = np.clip(certainty, 0.0, 1.0)
        
        # Convert certainty to uncertainty (1 - certainty)
        uncertainty = 1.0 - certainty
        
        # Store as float32
        self.forecast_uncertainty[daystring] = uncertainty.astype(np.float32)


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    lastgaelam = 0.0

    values_ext = np.append(values, last_value)

    for t in reversed(range(len(rewards))):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * values_ext[t + 1] * nonterminal - values_ext[t]
        lastgaelam = delta + gamma * lam * nonterminal * lastgaelam
        advantages[t] = lastgaelam

    returns = advantages + values
    return advantages, returns

import torch.nn.functional as F

def ppo_update(
    model,
    optimizer,
    obs,
    actions,
    old_log_probs,
    returns,
    advantages,
    clip_eps=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    n_epochs=10,
    batch_size=32,
    max_grad_norm=0.5,
    device="cpu"
):
    policy_losses = []
    value_losses = []
    entropies = []
    clip_fractions = []
    approx_kls = []

    obs = torch.tensor(obs, dtype=torch.float32, device=device)
    actions = torch.tensor(actions, dtype=torch.long, device=device)
    old_log_probs = torch.tensor(old_log_probs, dtype=torch.float32, device=device)
    returns = torch.tensor(returns, dtype=torch.float32, device=device)
    advantages = torch.tensor(advantages, dtype=torch.float32, device=device)

    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    n = obs.shape[0]
    idxs = np.arange(n)

    for _ in range(n_epochs):
        np.random.shuffle(idxs)

        for start in range(0, n, batch_size):
            mb_idx = idxs[start:start + batch_size]

            mb_obs = obs[mb_idx]
            mb_actions = actions[mb_idx]
            mb_old_log_probs = old_log_probs[mb_idx]
            mb_returns = returns[mb_idx]
            mb_advantages = advantages[mb_idx]

            new_log_probs, entropy, values = model.evaluate_actions(mb_obs, mb_actions)

            ratio = torch.exp(new_log_probs - mb_old_log_probs)
            surr1 = ratio * mb_advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * mb_advantages

            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(values, mb_returns)
            entropy_bonus = entropy.mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy_bonus

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            policy_losses.append(policy_loss.item())
            value_losses.append(value_loss.item())
            entropies.append(entropy_bonus.item())

            with torch.no_grad():
                clip_frac = ((ratio - 1.0).abs() > clip_eps).float().mean().item()
                approx_kl = (mb_old_log_probs - new_log_probs).mean().item()
            clip_fractions.append(clip_frac)
            approx_kls.append(approx_kl)

    # Explained variance: how well the value function predicts returns.
    # Goes from 0 (random baseline) to 1 (perfect prediction).
    with torch.no_grad():
        _, final_vals = model.get_logits_and_value(obs)
        final_vals = final_vals.squeeze(-1)
        var_returns = returns.var()
        explained_var = float(
            (1.0 - (returns - final_vals).var() / (var_returns + 1e-8)).item()
        )

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else np.nan,
        "value_loss": float(np.mean(value_losses)) if value_losses else np.nan,
        "entropy": float(np.mean(entropies)) if entropies else np.nan,
        "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else np.nan,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else np.nan,
        "explained_variance": float(np.clip(explained_var, -1.0, 1.0)),
    }



