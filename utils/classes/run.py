import pandas as pd
import numpy as np
import sys
import os
from utils.classes.agents import Agents
from utils.classes.data import Data
from utils.classes.benchmark import Benchmark
from multiprocessing import Pool, Manager, Lock
from concurrent.futures import ProcessPoolExecutor, as_completed

class Run:
    def __init__(self, config: dict):
        # initialize main components of the simulation
        self.config = config
        self.agents = Agents(config)
        self.data = Data(config)

        # define the simulation period. If applicable, extend the range in the case where data extension is used
        self.start_date = self.data.start_date
        self.end_date = self.data.end_date
        self.n_days = (pd.to_datetime(self.end_date) - pd.to_datetime(self.start_date)).days

        # storage for prices
        self.spot_prices = {}
        self.balancing_prices = {}

        # balancing settlement config — selectable per scenario
        bal_cfg = config.get("environment", {}).get("balancing", {})
        self.settlement_mode = bal_cfg.get("settlement_mode", "single_price")
        self.penalty_multiplier = float(bal_cfg.get("penalty_multiplier", 1.3))
        # Per-MWh imbalance fee charged on absolute deviation (NOK/MWh).
        # Typical Nordic value is 1.15 EUR/MWh ≈ 13 NOK/MWh.
        self.imbalance_fee_nok_per_mwh = float(bal_cfg.get("imbalance_fee_nok_per_mwh", 0.0))

        # Deterministic benchmark days for low-noise learning curves.
        # Built only if config.benchmarks.enabled = true; otherwise inert.
        self.benchmark = Benchmark(config, self.data, self.agents, self)

    def execute(self, multithread: bool = False, rollout_days: int = 32) -> dict:
        """ This function executes all market cycles, consisting of 
        a day_ahead market clearance followed by a balancing market clearance, 
        for each day in the simulation period. Below, the main steps in the loop 
        are outlined:
        1: Agents use data and strategies to submit bidding curves.
        2: The DA-market is cleared using the bidding curves, to ensure demand is met 
           as cheaply as possible. From this step, schedules are made for each agent.
        3: Balancing prices are formed based on DA schedules, actual demand and realized power production.
        4: Agents must use the balancing market to ensure their schedules are met.

        """
        if not multithread:
            # Untrained-policy baseline benchmark (update_index = 0).
            if self.benchmark.enabled:
                self.benchmark.evaluate(update_index=0)

            last_progress = 0
            for day in range(self.n_days):
                current_date = pd.to_datetime(self.start_date) + pd.Timedelta(days=day)
                daystring = current_date.strftime("%Y-%m-%d")
                
                progress = (day + 1) / self.n_days
                bar_length = 40
                filled_length = int(bar_length * progress)
                bar = '█' * filled_length + '-' * (bar_length - filled_length)
                print(f'\rProgress: [{bar}] {int(progress * 100)}%', end='', flush=True)
                
                ####### DA Stage #######
                # Step 1: Creating bidding curves
                # Compute forecast uncertainty for all wind agents for this day
                for agent_key, agent in self.agents.agents.items():
                    if hasattr(agent, "compute_and_store_forecast_uncertainty"):
                        agent.compute_and_store_forecast_uncertainty(self.data, daystring)
                
                market_context = self._build_market_context(daystring) # first, retrieve market context for RL purposes
                bidding_curves = self.agents.create_bidding_curves(self.data, daystring, market_context=market_context)

                # Step 2: clearing the DA-market
                hydro_demand_bids = getattr(self.agents, "_hydro_demand_bids", {})
                da_results = self._clear_da_market(bidding_curves, daystring,
                                                   extra_demand_bids=hydro_demand_bids)
                self.spot_prices[daystring] = da_results["spot_prices"]
                self.agents.settle_da_market(daystring, self.spot_prices[daystring])

                ####### Balancing Stage #######
                # Step 3: forming balancing prices
                balancing_results = self._form_balancing_prices(da_results, daystring)
                self.balancing_prices[daystring] = balancing_results["balancing_prices"]

                # Step 4: agents must use the balancing market to ensure their schedules are met
                self.agents.settle_balancing_market(
                    daystring,
                    balancing_results,
                    da_prices=da_results["spot_prices"],
                    settlement_mode=self.settlement_mode,
                    penalty_mult=self.penalty_multiplier,
                    imbalance_fee_nok_per_mwh=self.imbalance_fee_nok_per_mwh,
                )

                # Step 5: update experience bank for learning agents

                # Each day is its own episode — done=True so GAE doesn't bootstrap
                # across day boundaries (daily revenue has no cross-day state continuity).
                done = (day == self.n_days - 1)

                # store one transition for each RL agent
                self.agents.store_rl_transitions(daystring, done=True)

                # optional legacy/tabular learning
                self.agents.update_experience_bank(daystring, da_results, balancing_results)

                # update PPO every rollout_days or at the end
                should_update = ((day + 1) % rollout_days == 0) or done

                if should_update:
                    if done:
                        self.agents.update_rl_agents(next_obs_dict=None, done=True)
                    else:
                        # build next day's observations for bootstrap values
                        next_date = current_date + pd.Timedelta(days=1)
                        next_daystring = next_date.strftime("%Y-%m-%d")
                        next_market_context = self._build_market_context(next_daystring)

                        next_obs_dict = {}
                        for agent_key, agent in self.agents.agents.items():
                            if not getattr(agent, "learning", False):
                                continue
                            next_obs_dict[agent_key] = agent.build_observation(
                                self.data,
                                next_daystring,
                                market_context={
                                    "prev_da_prices": next_market_context["prev_da_prices"],
                                    "prev_balancing_prices": next_market_context["prev_balancing_prices"],
                                    "prev_schedule": next_market_context["prev_schedule"][agent_key],
                                    "prev_imbalance": next_market_context["prev_imbalance"][agent_key],
                                }
                            )

                        self.agents.update_rl_agents(next_obs_dict=next_obs_dict, done=False)

                    # Benchmark eval after the just-applied PPO update.
                    if self.benchmark.enabled:
                        self.benchmark.evaluate(update_index=self.benchmark.next_update_index())
            print()
            return {
                "agents": self.agents,
                "data": self.data,
                "spot_prices": self.spot_prices,
                "balancing_prices": self.balancing_prices,
            }



    def _run_daily_process(self, experience_bank, lock, daystring: str):
        # Step 1: Retrieve experience from experience bank, and update agents' internal state.
        with lock:
            experience = self.experience_bank.read_experience(daystring)
        
        self.agents.update_agent_experience(experience)

        # Step 2: Creating bidding curves
        bidding_curves = self.agents.create_bidding_curves(self.data, daystring)

        # Step 3: clearing the DA-market
        da_results = self._clear_da_market(bidding_curves, daystring)
        self.spot_prices[daystring] = da_results["spot_prices"]
        self.agents.settle_da_market(daystring, self.spot_prices[daystring])

        # Step 4: forming balancing prices
        balancing_results = self._form_balancing_prices(da_results, daystring)
        self.balancing_prices[daystring] = balancing_results["balancing_prices"]

        # Step 5: agents must use the balancing market to ensure their schedules are met
        self.agents.settle_balancing_market(
            daystring,
            balancing_results,
            imbalance_fee_nok_per_mwh=self.imbalance_fee_nok_per_mwh,
        )

        # Step 6: update experience bank
        new_experience = self.agents.collect_experience(daystring, da_results, balancing_results)
        with lock:
            self.experience_bank.write_experience(daystring, new_experience)
    
    
    def _clear_da_market(self, bidding_curves: dict, daystring: str,
                         real_time_values: bool = False,
                         extra_demand_bids: dict = None,
                         write_schedules: bool = True) -> dict:
        """Clears the DA market for every time step.

        When consumer agents are present their demand bids are used to form the
        demand side of a two-sided uniform-price auction.  If no consumer agents
        are configured the original flat-demand clearing is used as a fallback.

        extra_demand_bids: optional {agent_key: {time_slot: {price: cum_demand}}} for
        hydro agents submitting buy-side bids (asymmetry mode). Keyed by the hydro
        agent's own key so demand dispatch is stored on the agent.
        """
        extra_demand_bids = extra_demand_bids or {}
        num_timesteps = 96
        spot_prices = np.zeros(num_timesteps)
        dispatch = {name: np.zeros(num_timesteps) for name in bidding_curves}
        # Extra dispatch tracking for hydro demand bids
        extra_dispatch = {k: np.zeros(num_timesteps) for k in extra_demand_bids}

        producer_keys = [
            k for k in bidding_curves
            if getattr(self.agents.agents[k], "agent_type", "producer") == "producer"
        ]
        consumer_keys = [
            k for k in bidding_curves
            if getattr(self.agents.agents[k], "agent_type", "producer") == "consumer"
        ]

        flat_demand_cfg = self.config.get("environment", {}).get("flat_demand", [300.0])
        flat_demand = float(flat_demand_cfg[0]) if isinstance(flat_demand_cfg, list) else float(flat_demand_cfg)
        use_consumers = len(consumer_keys) > 0 or len(extra_demand_bids) > 0

        for timestep in range(num_timesteps):
            # --- supply side: incremental offers sorted ascending ---
            supply_offers = []
            for name in producer_keys:
                prev = 0.0
                for price, cum_qty in sorted(bidding_curves[name][timestep].items(), key=lambda x: float(x[0])):
                    price, cum_qty = float(price), float(cum_qty)
                    if cum_qty > prev:
                        supply_offers.append((price, cum_qty - prev, name))
                        prev = cum_qty
            supply_offers.sort(key=lambda x: x[0])

            if use_consumers:
                # --- demand side: incremental bids sorted descending ---
                demand_bids = []
                for name in consumer_keys:
                    prev = 0.0
                    for price, cum_dem in sorted(bidding_curves[name][timestep].items(),
                                                 key=lambda x: float(x[0]), reverse=True):
                        price, cum_dem = float(price), float(cum_dem)
                        if cum_dem > prev:
                            demand_bids.append((price, cum_dem - prev, name))
                            prev = cum_dem

                # Add hydro buy-side bids as extra demand
                for hyd_key, hyd_bids in extra_demand_bids.items():
                    prev = 0.0
                    for price, cum_dem in sorted(hyd_bids[timestep].items(),
                                                 key=lambda x: float(x[0]), reverse=True):
                        price, cum_dem = float(price), float(cum_dem)
                        if cum_dem > prev:
                            demand_bids.append((price, cum_dem - prev, hyd_key + "_hyd_dem"))
                            prev = cum_dem

                demand_bids.sort(key=lambda x: x[0], reverse=True)

                clearing_price, s_disp, d_disp = self._two_sided_clear(supply_offers, demand_bids)
                for name, qty in s_disp.items():
                    dispatch[name][timestep] = qty
                for name, qty in d_disp.items():
                    if name.endswith("_hyd_dem"):
                        hyd_key = name[:-8]
                        if hyd_key in extra_dispatch:
                            extra_dispatch[hyd_key][timestep] = qty
                    else:
                        dispatch[name][timestep] = qty
            else:
                clearing_price, s_disp = self._one_sided_clear(supply_offers, flat_demand)
                for name, qty in s_disp.items():
                    dispatch[name][timestep] = qty

            spot_prices[timestep] = clearing_price

            if not real_time_values and write_schedules:
                for name in bidding_curves:
                    agent = self.agents.agents[name]
                    if not hasattr(agent, "DA_schedule"):
                        agent.DA_schedule = {}
                    if daystring not in agent.DA_schedule:
                        agent.DA_schedule[daystring] = np.zeros(num_timesteps)
                    agent.DA_schedule[daystring][timestep] = dispatch[name][timestep]

        # Store hydro demand dispatch on the hydro agents
        if not real_time_values and write_schedules:
            for hyd_key, dem_disp in extra_dispatch.items():
                if hyd_key in self.agents.agents:
                    hyd_agent = self.agents.agents[hyd_key]
                    hyd_agent.hydro_demand_schedule[daystring] = dem_disp

        return {
            "spot_prices": spot_prices,
            "dispatch": dispatch,
            "demand_mw": flat_demand,
        }

    def _one_sided_clear(self, supply_offers: list, demand: float):
        """Merit-order clearing against a fixed demand level. Returns (clearing_price, dispatch dict)."""
        agent_dispatch = {name: 0.0 for _, _, name in supply_offers}
        cumulative = 0.0
        clearing_price = 0.0

        price_groups = {}
        for price, qty, name in supply_offers:
            price_groups.setdefault(price, []).append((qty, name))

        for price in sorted(price_groups.keys()):
            if cumulative >= demand:
                break
            offers = price_groups[price]
            total = sum(q for q, _ in offers)
            remaining = demand - cumulative
            if total <= remaining:
                for qty, name in offers:
                    agent_dispatch[name] += qty
                cumulative += total
                clearing_price = price
            else:
                ratio = remaining / total
                for qty, name in offers:
                    agent_dispatch[name] += qty * ratio
                cumulative += remaining
                clearing_price = price
                break

        if cumulative < demand:
            clearing_price = 3000.0

        return clearing_price, agent_dispatch

    def _two_sided_clear(self, supply_offers: list, demand_bids: list):
        """Uniform-price double auction.

        supply_offers : [(price, qty, agent)] ascending by price
        demand_bids   : [(max_price, qty, agent)] descending by max_price

        Returns (clearing_price, supply_dispatch, demand_dispatch).
        The clearing price is the lowest price at which cumulative supply >= cumulative demand.
        """
        supply_dispatch = {name: 0.0 for _, _, name in supply_offers}
        demand_dispatch = {name: 0.0 for _, _, name in demand_bids}

        if not supply_offers or not demand_bids:
            return 0.0, supply_dispatch, demand_dispatch

        max_demand_price = max((p for p, _, _ in demand_bids), default=0.0)
        candidate_prices = sorted(
            p for p in ({p for p, _, _ in supply_offers} | {p for p, _, _ in demand_bids})
            if p <= max_demand_price
        )

        # Find lowest price where cumulative supply >= cumulative demand
        clearing_price = 3000.0
        found = False
        for p in candidate_prices:
            cs = sum(q for sp, q, _ in supply_offers if sp <= p)
            cd = sum(q for dp, q, _ in demand_bids if dp >= p)
            if cs >= cd:
                clearing_price = p
                found = True
                break

        # Scarcity: all supply dispatched, demand rationed pro-rata
        if not found:
            total_supply = sum(q for _, q, _ in supply_offers)
            total_demand = sum(q for _, q, _ in demand_bids)
            ratio = total_supply / total_demand if total_demand > 0 else 0.0
            for _, q, name in supply_offers:
                supply_dispatch[name] += q
            for _, q, name in demand_bids:
                demand_dispatch[name] += q * ratio
            return clearing_price, supply_dispatch, demand_dispatch

        cleared_volume = sum(q for dp, q, _ in demand_bids if dp >= clearing_price)

        # Dispatch supply: fully accepted below clearing_price, pro-rata at clearing_price
        below_supply = sum(q for sp, q, _ in supply_offers if sp < clearing_price)
        at_clearing_supply = [(q, name) for sp, q, name in supply_offers if sp == clearing_price]
        total_at_clearing = sum(q for q, _ in at_clearing_supply)
        needed_at_clearing = max(cleared_volume - below_supply, 0.0)
        ratio_s = (needed_at_clearing / total_at_clearing) if total_at_clearing > 0 else 0.0
        ratio_s = min(ratio_s, 1.0)

        for sp, q, name in supply_offers:
            if sp < clearing_price:
                supply_dispatch[name] += q
            elif sp == clearing_price:
                supply_dispatch[name] += q * ratio_s

        # Dispatch demand: fully served above clearing_price, pro-rata at clearing_price
        above_demand = sum(q for dp, q, _ in demand_bids if dp > clearing_price)
        at_clearing_demand = [(q, name) for dp, q, name in demand_bids if dp == clearing_price]
        total_at_clearing_d = sum(q for q, _ in at_clearing_demand)
        needed_at_clearing_d = max(cleared_volume - above_demand, 0.0)
        ratio_d = (needed_at_clearing_d / total_at_clearing_d) if total_at_clearing_d > 0 else 0.0
        ratio_d = min(ratio_d, 1.0)

        for dp, q, name in demand_bids:
            if dp > clearing_price:
                demand_dispatch[name] += q
            elif dp == clearing_price:
                demand_dispatch[name] += q * ratio_d

        return clearing_price, supply_dispatch, demand_dispatch

    def _form_balancing_prices(self, da_results: dict, daystring: str) -> np.ndarray:
        real_results = self._calculate_real_prices(daystring)

        # Aggregate system imbalance (96-vector): sum of (real_prod - DA_schedule) across producers.
        # Positive = system long (over-produced), negative = system short (under-produced).
        system_imbalance = np.zeros(96, dtype=np.float32)
        for agent_key, agent in self.agents.agents.items():
            if getattr(agent, "agent_type", "producer") == "producer":
                real_prod = real_results["dispatch"].get(agent_key, np.zeros(96))
                da_sched = da_results["dispatch"].get(agent_key, np.zeros(96))
                system_imbalance += np.asarray(real_prod) - np.asarray(da_sched)

        balancing_results = {
            "balancing_prices": real_results["spot_prices"],
            "real_production": real_results["dispatch"],
            "system_imbalance": system_imbalance,
        }
        return balancing_results
    
    def _calculate_real_prices(self, daystring: str) -> np.ndarray:
        """ Calculate real prices based on an ideal situation where wind producers bid exactly what they produce in real time.
        """
        real_bidding_curves = self.agents.create_bidding_curves(self.data, daystring, real_time_values=True)
        real_results = self._clear_da_market(real_bidding_curves, daystring, real_time_values=True)
        return real_results
    
    def _clear_balancing_market(self, da_results: dict, balancing_prices: np.ndarray):
        for agent in self.agents.agents.values():
            for daystring, da_schedule in agent.DA_schedule.items():
                if daystring not in agent.balancing_schedule:
                    agent.balancing_schedule[daystring] = np.zeros_like(da_schedule)
                imbalance = da_schedule - da_schedule
                agent.balancing_schedule[daystring] += imbalance * balancing_prices

    def _build_market_context(self, daystring: str) -> dict:
        current_date = pd.to_datetime(daystring)
        prev_date = (current_date - pd.Timedelta(days=1)).strftime("%Y-%m-%d")

        if prev_date in self.spot_prices:
            prev_da_prices = self.spot_prices[prev_date]
        else:
            prev_da_prices = np.zeros(96, dtype=np.float32)

        if prev_date in self.balancing_prices:
            prev_balancing_prices = self.balancing_prices[prev_date]
        else:
            prev_balancing_prices = np.zeros(96, dtype=np.float32)

        context = {
            "prev_da_prices": prev_da_prices,
            "prev_balancing_prices": prev_balancing_prices,
            "prev_schedule": {},
            "prev_imbalance": {},
            "prev_imbalance_cost": {},
            "prev_forecast_uncertainty": {},
        }

        for agent_key, agent in self.agents.agents.items():
            if hasattr(agent, "DA_schedule") and prev_date in agent.DA_schedule:
                context["prev_schedule"][agent_key] = agent.DA_schedule[prev_date]
            else:
                context["prev_schedule"][agent_key] = np.zeros(96, dtype=np.float32)

            if hasattr(agent, "balancing_schedule") and prev_date in agent.balancing_schedule:
                context["prev_imbalance"][agent_key] = agent.balancing_schedule[prev_date]
            else:
                context["prev_imbalance"][agent_key] = np.zeros(96, dtype=np.float32)

            # imbalance_cost = balancing revenue (positive = earned, negative = paid)
            if hasattr(agent, "balancing_revenue") and prev_date in agent.balancing_revenue:
                context["prev_imbalance_cost"][agent_key] = agent.balancing_revenue[prev_date]
            else:
                context["prev_imbalance_cost"][agent_key] = np.zeros(96, dtype=np.float32)

            if hasattr(agent, "forecast_uncertainty") and prev_date in agent.forecast_uncertainty:
                context["prev_forecast_uncertainty"][agent_key] = agent.forecast_uncertainty[prev_date]
            else:
                context["prev_forecast_uncertainty"][agent_key] = np.zeros(96, dtype=np.float32)

        return context

