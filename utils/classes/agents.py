from .hydro_agent import HydroAgent
from .wind_agent import WindAgent
from .consumer_agent import ConsumerAgent
import numpy as np
from scipy.ndimage import gaussian_filter

class Agents:
    def __init__(self, config: dict):
        self.agents = self._initialize_agents(config)

    def _initialize_agents(self, config: dict) -> dict:
        agents = {}
        agents_config = config.get("agents", {})
        for agent_key, agent_config in agents_config.items():
            bidding_curve_type = agent_config.get("bidding_curve")
            if bidding_curve_type == "hydro":
                agent = HydroAgent(agent_config, config)
            elif bidding_curve_type == "wind":
                agent = WindAgent(agent_config, config)
            elif bidding_curve_type == "consumer":
                agent = ConsumerAgent(agent_config, config)
            else:
                # Default or raise error
                raise ValueError(f"Unknown bidding_curve type: {bidding_curve_type}")
            agents[agent_key] = agent
        return agents
    
    def create_bidding_curves(self, data, daystring, real_time_values=False, market_context=None):
        bids = {}
        self._hydro_demand_bids = {}  # keyed by agent_key, for hydro buy-side bids

        for agent_key, agent in self.agents.items():
            if market_context is not None:
                agent_context = {
                    "prev_da_prices": market_context.get("prev_da_prices", np.zeros(96, dtype=np.float32)),
                    "prev_balancing_prices": market_context.get("prev_balancing_prices", np.zeros(96, dtype=np.float32)),
                    "prev_schedule": market_context.get("prev_schedule", {}).get(agent_key, np.zeros(96, dtype=np.float32)),
                    "prev_imbalance": market_context.get("prev_imbalance", {}).get(agent_key, np.zeros(96, dtype=np.float32)),
                    "prev_imbalance_cost": market_context.get("prev_imbalance_cost", {}).get(agent_key, np.zeros(96, dtype=np.float32)),
                    "prev_forecast_uncertainty": market_context.get("prev_forecast_uncertainty", {}).get(agent_key, np.zeros(96, dtype=np.float32))
                }
            else:
                agent_context = None

            bids[agent_key] = agent.create_bidding_curve(
                data,
                daystring,
                real_time_values=real_time_values,
                market_context=agent_context
            )

            # Collect demand-side bids from hydro agents (asymmetry mode)
            if hasattr(agent, "create_demand_bids") and not real_time_values:
                dem = agent.create_demand_bids(data, daystring)
                if dem is not None:
                    self._hydro_demand_bids[agent_key] = dem

        return bids
    
    def settle_da_market(self, daystring, spot_prices):
        """ This function iterates through each agent and makes it settle the DA market based on the schedules it got from the market clearing.
        """
        for agent_key, agent in self.agents.items():
            agent_commitments = agent.DA_schedule[daystring]
            if getattr(agent, "agent_type", "producer") == "consumer":
                # Consumers pay spot price for their scheduled consumption (negative = cost)
                agent.DA_revenue[daystring] = -spot_prices * agent_commitments
            else:
                agent.DA_revenue[daystring] = spot_prices * agent_commitments
                # Hydro with demand bids: subtract cost of purchased power from DA revenue
                if hasattr(agent, "hydro_demand_schedule") and daystring in agent.hydro_demand_schedule:
                    agent.DA_revenue[daystring] -= spot_prices * agent.hydro_demand_schedule[daystring]

    def _settle_imbalance(self, agent, daystring, imbalance, bal_prices, da_prices,
                          settlement_mode, penalty_mult, system_imbalance):
        """Compute per-timeslot balancing revenue for one agent based on settlement mode.

        Returns a 96-vector of balancing revenue (positive = earned, negative = cost).
        """
        is_consumer = getattr(agent, "agent_type", "producer") == "consumer"

        if settlement_mode == "single_price":
            if is_consumer:
                return -bal_prices * imbalance
            return bal_prices * imbalance

        elif settlement_mode == "single_price_penalty":
            # Surplus is paid less; deficit costs more (penalty_mult is the asymmetry factor).
            # For consumers the sign convention flips.
            revenue = np.where(
                imbalance > 0,
                bal_prices * imbalance / penalty_mult,
                bal_prices * imbalance * penalty_mult,
            )
            return -revenue if is_consumer else revenue

        elif settlement_mode == "two_price":
            # Nordic two-price: you are only rewarded when you help the system.
            # system_imbalance > 0 → system long; < 0 → system short.
            sys_long = system_imbalance > 0  # boolean mask per timeslot

            if is_consumer:
                # Consumer surplus = over-consumed = helps system if system is short
                consumer_surplus = imbalance > 0
                # Consumer deficit = under-consumed = helps system if system is long
                consumer_deficit = imbalance < 0

                effective_price = np.where(
                    (consumer_surplus & ~sys_long) | (consumer_deficit & sys_long),
                    bal_prices,  # helping the system — use balancing price
                    np.where(
                        consumer_surplus,
                        np.maximum(da_prices, bal_prices),  # hurting (adding to long)
                        np.minimum(da_prices, bal_prices),  # hurting (adding to short)
                    )
                )
                return -effective_price * imbalance

            else:
                # Producer surplus = over-produced
                prod_surplus = imbalance > 0
                # Producer deficit = under-produced

                effective_price = np.where(
                    (prod_surplus & ~sys_long) | (~prod_surplus & sys_long),
                    bal_prices,  # helping the system — use balancing price
                    np.where(
                        prod_surplus,
                        np.minimum(da_prices, bal_prices),  # hurting (adds to long) — paid less
                        np.maximum(da_prices, bal_prices),  # hurting (adds to short) — pays more
                    )
                )
                return effective_price * imbalance

        else:
            raise ValueError(f"Unknown settlement_mode: {settlement_mode!r}")

    def settle_balancing_market(self, daystring, balancing_results,
                                da_prices=None, settlement_mode="single_price",
                                penalty_mult=1.3, imbalance_fee_nok_per_mwh=0.0):
        """Settle the balancing market for all agents.

        settlement_mode options:
          "single_price"         — current behavior: imbalance * bal_price (system-helpful is rewarded)
          "single_price_penalty" — same sign logic but surplus paid less / deficit costs more
          "two_price"            — Nordic model: only system-helpful imbalances settle at bal_price

        imbalance_fee_nok_per_mwh: flat TSO fee (NOK/MWh) charged on absolute energy
            imbalance, regardless of direction. Models the Statnett/ENTSO-E imbalance
            fee (typically ~1.15 EUR/MWh ≈ 13 NOK/MWh). Applied to ALL agents so the
            comparison between fixed and learned policies stays fair.
        """
        bal_prices = np.asarray(balancing_results["balancing_prices"], dtype=np.float64)
        system_imbalance = np.asarray(
            balancing_results.get("system_imbalance", np.zeros(96)), dtype=np.float64
        )
        if da_prices is None:
            da_prices = bal_prices  # fallback: no difference between modes
        da_prices = np.asarray(da_prices, dtype=np.float64)

        for agent_key, agent in self.agents.items():
            commitments = agent.DA_schedule[daystring]
            real_production = balancing_results["real_production"].get(agent_key, commitments)

            # Net commitment for hydro with demand bids: supply - demand
            if hasattr(agent, "hydro_demand_schedule") and daystring in agent.hydro_demand_schedule:
                net_commitment = np.asarray(commitments) - np.asarray(agent.hydro_demand_schedule[daystring])
            else:
                net_commitment = np.asarray(commitments)

            imbalance = np.asarray(real_production) - net_commitment

            revenue = self._settle_imbalance(
                agent, daystring, imbalance, bal_prices, da_prices,
                settlement_mode, penalty_mult, system_imbalance
            )

            if imbalance_fee_nok_per_mwh > 0.0:
                # |imbalance| MW × 0.25 h = MWh per 15-min slot; multiplied by fee NOK/MWh.
                fee = imbalance_fee_nok_per_mwh * np.abs(imbalance) * 0.25
                revenue = revenue - fee

            agent.balancing_schedule[daystring] = imbalance
            agent.balancing_revenue[daystring] = revenue

    def update_experience_bank(self, daystring, _da_results, _balancing_results):
        """ This function updates the experience bank for learning agents based on the results from the DA and balancing markets.
        """
        for agent_key, agent in self.agents.items():
            if not hasattr(agent, "experience_bank"):
                continue
            
            da_revenue = agent.DA_revenue[daystring]
            balancing_revenue = agent.balancing_revenue[daystring]
            total_revenue = list(da_revenue + balancing_revenue)
            strategy = agent.strategy_logs[daystring]
            
            # retrieve the experience grids
            try:
                exp_grid, avg_grid, smoothed_avg_grid = agent.experience_bank
            except AttributeError:
                print(f"Agent {agent_key} does not have an experience bank.")
                continue

            for profit, strategy in zip(total_revenue, strategy): 
                # extract the indices i need to edit the right cells
                experience_index = strategy[1]
                strategy_index = int((strategy[0] / 2) * 50) - 1
                
                # update the number of experiences and extract it
                exp_grid[experience_index, strategy_index] += 1
                experience_number = exp_grid[experience_index, strategy_index]
                
                # update the average grid with the new average after this iteration
                previous_avg = avg_grid[experience_index, strategy_index]
                new_avg = (previous_avg * (experience_number - 1) + profit) / experience_number
                avg_grid[experience_index, strategy_index] = new_avg

                # do new smoothing of average grid
                smoothed_avg_grid = gaussian_filter(avg_grid, sigma=agent.grid_smoothing_sigma)

            agent.experience_bank = (exp_grid, avg_grid, smoothed_avg_grid)

    def store_rl_transitions(self, daystring, done=False):
        for agent_key, agent in self.agents.items():
            if not getattr(agent, "learning", False):
                continue
            agent.store_transition(daystring, done=done)

    
    def update_rl_agents(self, next_obs_dict=None, done=False):
        for agent_key, agent in self.agents.items():
            if not getattr(agent, "learning", False):
                continue

            if done or next_obs_dict is None:
                last_value = 0.0
            else:
                last_value = agent.estimate_value(next_obs_dict[agent_key])

            agent.update_policy(last_value=last_value)
        