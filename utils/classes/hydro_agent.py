class HydroAgent:
    def __init__(self, config: dict, global_config: dict = None):
        self.config = config
        self.global_config = global_config
        self.agent_type = "producer"
        self.name = config.get("name", "Hydro Agent")
        self.price_zone = config["price_zone"]
        self.strategy = config.get("strategy", "fixed")
        self.installed_capacity = config.get("installed_capacity", 0)

        # Supply curve shape: exponent < 1 = convex (flat at low quantity, steep near capacity).
        # Default 0.33 makes hydro release most of its capacity in a narrow band near the water value.
        self.curve_exponent = float(config.get("curve_exponent", 0.33))

        # Asymmetric buy-side bidding (pumped hydro / re-dispatch).
        # When enabled, hydro also submits demand bids below the water value threshold.
        asym = config.get("asymmetry", {})
        self.asymmetry_enabled = bool(asym.get("enabled", False))
        self.buy_exponent = float(asym.get("buy_exponent", 2.0))
        self.buy_offset_nok = float(asym.get("buy_offset_nok", 30.0))

        # Schedules and revenues
        self.DA_schedule = {}
        self.balancing_schedule = {}
        self.DA_revenue = {}
        self.balancing_revenue = {}
        self.hydro_demand_schedule = {}  # demand dispatch from buy-side bids

    def create_bidding_curve(self, data, daystring, real_time_values=False, market_context=None):
        """
        For each day, the hydro agent delivers a supply bidding curve at each time step.
        Curve shape is controlled by curve_exponent (default 0.33 = convex: flat at low
        quantity, steep near capacity).
        """
        bids = {}
        for time_slot in range(96):
            water_value = self._determine_water_value(data, daystring, time_slot)

            elasticity_range = self.config["elasticity_range_nok"]
            price_max_cap = water_value
            price_min_cap = water_value - elasticity_range

            points_between = [
                price_min_cap + i * (price_max_cap - price_min_cap) / (50 - 1)
                for i in range(50)
            ]
            bidding_amounts = [
                self.installed_capacity * ((price - price_min_cap) / (price_max_cap - price_min_cap)) ** self.curve_exponent
                for price in points_between
            ]
            bid = {price: amount for price, amount in zip(points_between, bidding_amounts)}
            bids[time_slot] = bid

        return bids

    def create_demand_bids(self, data, daystring):
        """Return buy-side demand bids for each time slot, or None if asymmetry is disabled.

        When the spot price drops below (water_value - buy_offset_nok), hydro is willing to
        consume power (e.g. pump water uphill). The demand curve is concave: willingness to
        buy increases as price falls further below the buy threshold.

        Returns {time_slot: {price: cumulative_demand_mw}} in the same format as consumer bids
        (decreasing cumulative demand with increasing price).
        """
        if not self.asymmetry_enabled:
            return None

        demand_bids = {}
        for time_slot in range(96):
            water_value = self._determine_water_value(data, daystring, time_slot)
            buy_threshold = water_value - self.buy_offset_nok

            # Buying range: from buy_threshold down to buy_threshold - elasticity_range
            elasticity_range = self.config["elasticity_range_nok"]
            price_low = buy_threshold - elasticity_range
            price_high = buy_threshold

            points = [
                price_low + i * (price_high - price_low) / (50 - 1)
                for i in range(50)
            ]
            # Cumulative demand: max at lowest price, 0 at threshold.
            # quantity rises as price falls below buy_threshold.
            demands = [
                self.installed_capacity * ((price_high - price) / (price_high - price_low)) ** self.buy_exponent
                for price in points
            ]

            bid = {}
            bid[float(price_high + 0.01)] = 0.0  # drops out above threshold
            for p, d in zip(reversed(points), reversed(demands)):
                bid[float(p)] = float(d)
            bid[-5000.0] = float(self.installed_capacity)  # always willing to buy at very low prices

            demand_bids[time_slot] = bid

        return demand_bids

    def _determine_water_value(self, data, daystring, time_slot):
        """ This function estimates the water value for a given time slot, based on hydro balance and
        balance-water value curves described in the config file."""
        # Retrieve the relevant hydro balance
        hour = time_slot // 4
        hydro_balance = data.hydro_data["hydro_balance"][self.price_zone][daystring][hour]

        # Retrieve the water value curve for the price zone
        curve = self.global_config["environment"]["water_value"]["curves"][self.price_zone]

        # Determine water value by interpolation
        water_value = self._get_water_value_from_curve(hydro_balance, curve)

        return water_value

    def __getattr__(self, name):
        # Backward-compat for pickled HydroAgent objects that predate these attributes.
        defaults = {
            "curve_exponent": 0.33,
            "asymmetry_enabled": False,
            "buy_exponent": 2.0,
            "buy_offset_nok": 30.0,
            "hydro_demand_schedule": {},
        }
        if name in defaults:
            return defaults[name]
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def _get_water_value_from_curve(self, balance, curve):
        """ Get water value by interpolating the water value curve for the zone. """
        # Sort curve by balance (first element)
        curve = sorted(curve, key=lambda x: x[0])
        
        balances = [point[0] for point in curve]
        values = [point[1] for point in curve]
        
        # If balance is below min, extrapolate using first two points
        if balance <= balances[0]:
            if len(balances) > 1:
                slope = (values[1] - values[0]) / (balances[1] - balances[0])
                return values[0] + slope * (balance - balances[0])
            else:
                return values[0]
        
        # If balance is above max, extrapolate using last two points
        if balance >= balances[-1]:
            if len(balances) > 1:
                slope = (values[-1] - values[-2]) / (balances[-1] - balances[-2])
                return values[-1] + slope * (balance - balances[-1])
            else:
                return values[-1]
        
        # Interpolate within range
        for i in range(len(balances) - 1):
            if balances[i] <= balance <= balances[i+1]:
                slope = (values[i+1] - values[i]) / (balances[i+1] - balances[i])
                return values[i] + slope * (balance - balances[i])
        
        return 50  # Fallback





