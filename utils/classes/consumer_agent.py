import numpy as np


class ConsumerAgent:
    def __init__(self, config: dict, global_config: dict = None):
        self.config = config
        self.global_config = global_config
        self.agent_type = "consumer"
        self.name = config.get("name", "Consumer Agent")
        self.strategy = config.get("strategy", "fixed")
        self.price_zone = config.get("price_zone", "NO1")

        # Base demand (MW). Can be overridden per time slot via demand_profile.
        self.base_demand = config.get("demand", 300.0)

        # demand_profile_source: "config" (default) or "data".
        # "config": use demand_profile list from YAML, or flat base_demand if absent.
        # "data":   load a quarter-hourly consumption series from the Data object each day
        #           (TODO: wire up once consumption data is fetched from the API).
        self.demand_profile_source = config.get("demand_profile_source", "config")

        # demand_profile: list of 96 quarter-hourly MW values. Falls back to flat base_demand.
        raw_profile = config.get("demand_profile", None)
        if raw_profile is not None:
            self.demand_profile = np.array(raw_profile, dtype=np.float64)
            if len(self.demand_profile) != 96:
                raise ValueError(f"demand_profile must have 96 entries, got {len(self.demand_profile)}")
        else:
            self.demand_profile = np.full(96, self.base_demand, dtype=np.float64)

        # Maximum willingness to pay (NOK/MWh). No consumption above this price.
        self.max_wtp = config.get("max_price", 3000.0)

        # Price range (NOK/MWh) over which demand responds. Analogous to hydro's elasticity_range_nok.
        # Preset shortcuts (overridden if elasticity_range_nok is set explicitly):
        #   "inelastic"     → elasticity_range_nok: 5,  demand_flex: 0.01
        #   "mildly_elastic"→ elasticity_range_nok: 15, demand_flex: 0.05
        #   "elastic"       → elasticity_range_nok: 50, demand_flex: 0.15
        elasticity_preset = config.get("elasticity_preset", None)
        preset_defaults = {
            "inelastic":      (5.0,  0.01),
            "mildly_elastic": (15.0, 0.05),
            "elastic":        (50.0, 0.15),
        }
        if elasticity_preset and elasticity_preset in preset_defaults:
            default_range, default_flex = preset_defaults[elasticity_preset]
        else:
            default_range, default_flex = 10.0, 0.03

        self.elasticity_range = config.get("elasticity_range_nok", default_range)
        # Fraction of demand that responds to price (e.g. 0.03 = 3% elastic, 97% inelastic).
        self.demand_flex = config.get("demand_flex", default_flex)

        # Schedules and costs (stored as negative numbers = costs)
        self.DA_schedule = {}
        self.balancing_schedule = {}
        self.DA_revenue = {}
        self.balancing_revenue = {}

    def _get_daily_profile(self, data, daystring):
        """Return 96-slot demand profile (MW) for the given day.

        When demand_profile_source == "data", attempt to load from the Data object.
        Falls back to the config-specified profile if data is unavailable.
        """
        if self.demand_profile_source == "data":
            # TODO: load real consumption data once the API is wired up.
            # Expected: data.consumption_data[self.price_zone][daystring]  →  96-element array (MW)
            # For now, fall through to the config profile.
            consumption_data = getattr(data, "consumption_data", {})
            zone_data = consumption_data.get(self.price_zone, {})
            if daystring in zone_data:
                profile = np.asarray(zone_data[daystring], dtype=np.float64)
                if len(profile) == 96:
                    return profile
        return self.demand_profile

    def create_bidding_curve(self, data, daystring, real_time_values=False, market_context=None):
        """
        Returns a demand bid dict {price: cumulative_demand} for each of 96 time slots.

        The curve is nearly flat (very inelastic by default):
          - At price <= max_wtp - elasticity_range : demand = base (full demand)
          - At price = max_wtp                     : demand = base * (1 - demand_flex)
          - Above max_wtp                           : demand = 0 (consumer drops out)

        Elasticity can be tuned via elasticity_preset ("inelastic", "mildly_elastic", "elastic")
        or via explicit elasticity_range_nok + demand_flex in the YAML.

        The clearing algorithm reads this in descending price order to extract
        incremental demand bids, so a *decreasing* cumulative quantity with
        increasing price is the correct format here.
        """
        daily_profile = self._get_daily_profile(data, daystring)

        bids = {}
        price_threshold = self.max_wtp - self.elasticity_range
        elastic_prices = np.linspace(price_threshold, self.max_wtp, 50)

        for time_slot in range(96):
            base = daily_profile[time_slot]

            # Linearly declining demand over the elastic range
            elastic_demands = base * (
                1.0 - self.demand_flex * (elastic_prices - price_threshold) / self.elasticity_range
            )

            bid = {}
            bid[-5000.0] = base          # always willing to buy at very low prices
            bid[price_threshold] = base   # full demand up to the threshold
            for p, d in zip(elastic_prices, elastic_demands):
                bid[float(p)] = float(d)
            bid[self.max_wtp + 0.01] = 0.0  # drops out above max WTP

            bids[time_slot] = bid

        return bids
