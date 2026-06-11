import numpy as np
import pandas as pd
from utils.classes.data_store import DataStore

class Data:
    """ This class organizes the data needed for simulations.
    Per now there is support for wind data and hydro ror data.
    When the object initializes, it should automatically fetch all relevant data based on config info.
    The main source of data is volue insights api.
    The class has functionality for data storage, to avoid using the api more than necessary.
    """
    def __init__(self, config: dict):
        # fetch config info
        self.data_config = config["data"]
        self.environment_config = config["environment"]
        
        # retrieve data through the data store
        self.start_date = self.data_config["time"]["start_day"]
        self.end_date = self.data_config["time"]["end_day"]
        self.start_date_source = self.data_config["time"]["start_day"]
        self.end_date_source = self.data_config["time"]["end_day"]
        self.data_store = DataStore()

        # load wind data and hydro data
        self.wind_data = self._load_wind_data()
        self._apply_wind_forecast_bias_correction()
        self.hydro_data = self._load_hydro_data()

        # if applicable, modify and extend wind and hydro data
        if self.data_config["data_extension"]["do_data_extension"]:
            ext_cfg = self.data_config["data_extension"]
            n_days = ext_cfg["number_of_days"]
            method = ext_cfg.get("method", "random_sampling")
            seed = ext_cfg.get("seed", None)
            rng = np.random.RandomState(seed)

            self.end_date = (pd.to_datetime(self.start_date) + pd.Timedelta(days=n_days)).strftime("%Y-%m-%d")

            # Build list of source days and their date strings
            n_source = (pd.to_datetime(self.end_date_source) - pd.to_datetime(self.start_date_source)).days + 1
            source_dates = [(pd.to_datetime(self.start_date_source) + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
                            for i in range(n_source)]

            # Pre-compute daily capacity factors for persistent sampling
            if method == "persistent_sampling":
                bandwidth = ext_cfg.get("persistence_bandwidth", 0.1)
                ref_zone = ext_cfg.get("persistence_zone",
                                       self.data_config["wind"]["price_zones"][0])
                zone_cap = self.wind_data["zone_capacity"].get(ref_zone, 1.0)
                source_cfs = np.array([
                    float(np.mean(self.wind_data["actual"][ref_zone][d])) / zone_cap
                    if d in self.wind_data["actual"].get(ref_zone, {}) else 0.5
                    for d in source_dates
                ])

            wind_data_synthetic = {
                "actual": {zone: {} for zone in self.data_config["wind"]["price_zones"]},
                "forecast": {zone: {} for zone in self.data_config["wind"]["price_zones"]},
            }
            hydro_data_synthetic = {
                "hydro_balance": {zone: {} for zone in self.data_config["hydro"]["price_zones"]}
            }

            prev_source_idx = None
            for day in range(n_days):
                if method == "persistent_sampling" and prev_source_idx is not None:
                    prev_cf = source_cfs[prev_source_idx]
                    weights = np.exp(-np.abs(source_cfs - prev_cf) / bandwidth)
                    weights /= weights.sum()
                    source_idx = rng.choice(n_source, p=weights)
                else:
                    source_idx = rng.randint(0, n_source)

                random_daystring = source_dates[source_idx]
                synthetic_daystring = (pd.to_datetime(self.start_date) + pd.Timedelta(days=day)).strftime("%Y-%m-%d")

                for zone in self.data_config["wind"]["price_zones"]:
                    wind_data_synthetic["actual"][zone][synthetic_daystring] = self.wind_data["actual"][zone][random_daystring]
                    wind_data_synthetic["forecast"][zone][synthetic_daystring] = self.wind_data["forecast"][zone][random_daystring]

                for zone in self.data_config["hydro"]["price_zones"]:
                    hydro_data_synthetic["hydro_balance"][zone][synthetic_daystring] = self.hydro_data["hydro_balance"][zone][random_daystring]

                prev_source_idx = source_idx

            wind_data_synthetic["zone_capacity"] = self.wind_data["zone_capacity"]

            self.wind_data = wind_data_synthetic
            self.hydro_data = hydro_data_synthetic


            



    ############ WIND ############

    def _apply_wind_forecast_bias_correction(self):
        """Multiply wind forecasts per zone by mean(actual) / mean(forecast_avg).

        Corrects systematic over/under-prediction so the corrected forecast mean
        matches the actual mean over the source period. Applied to both `avg` and
        every ensemble member so the spread used by uncertainty estimation scales
        consistently. No-op when config flag is missing or false.
        """
        cfg = self.data_config.get("wind", {}).get("bias_correction", {})
        if not cfg.get("enabled", False):
            return

        actual = self.wind_data.get("actual", {})
        forecast = self.wind_data.get("forecast", {})
        self.wind_forecast_bias_scalars = {}

        for zone in forecast:
            if zone not in actual:
                continue

            actual_vals = np.concatenate([
                np.asarray(arr, dtype=float) for arr in actual[zone].values()
            ])
            forecast_avg_vals = np.concatenate([
                np.asarray(forecast[zone][d]["avg"], dtype=float)
                for d in forecast[zone]
            ])

            mean_actual = float(np.mean(actual_vals))
            mean_forecast = float(np.mean(forecast_avg_vals))
            if mean_forecast <= 0:
                print(f"[bias correction] Skipping {zone}: mean forecast is {mean_forecast:.3f}.")
                continue

            scalar = mean_actual / mean_forecast
            self.wind_forecast_bias_scalars[zone] = scalar
            print(f"[bias correction] {zone}: mean_actual={mean_actual:.2f} MW, "
                  f"mean_forecast={mean_forecast:.2f} MW, scalar={scalar:.4f}")

            for d in forecast[zone]:
                bin_ = forecast[zone][d]
                bin_["avg"] = np.asarray(bin_["avg"], dtype=float) * scalar
                for k in list(bin_.get("ensembles", {}).keys()):
                    bin_["ensembles"][k] = np.asarray(bin_["ensembles"][k], dtype=float) * scalar

    def _load_wind_data(self): # stage 1
        """ Returns a dictionary with the two main types of wind data needed.
        The two types are fetched from each respective function.

        Wind data dictionary structure:
        * "actual": stage 1
            * "no1", "no2": stage 2
                * "2025-01-01": stage 3
                    * numpy array with 96 time steps for the day: stage 4
        * "forecast": stage 1
            * "no1", "no2": stage 2
                * "2025-01-01": stage 3
                    * ensembles (ens1, ens3 .. ens50): stage 4
                    * avg of ensembles: stage 4
        * "zone_capacity": stage 1
            * "no1", "no2": stage 2
                * capacity value: stage 3
        """
        wind_actual = self._get_wind_actual()
        wind_forecast = self._get_wind_forecast()
        zone_capacity = self._get_zone_capacity()
        return {
            "actual": wind_actual,
            "forecast": wind_forecast,
            "zone_capacity": zone_capacity
        }
    
    def _get_wind_actual(self): # stage 2
        """ The purpose of this function is to retrieve actual wind data for each price zone during the simulation period.
        The loop iterates over all price zones, and adds the wind data for each zone to a dictionary.
        """
        price_zones = self.data_config["wind"]["price_zones"]
        wind_actual = {}
        for zone in price_zones:
            wind_actual[zone] = self._get_wind_actual_for_zone(zone)
        return wind_actual
    
    def _get_wind_actual_for_zone(self, zone: str): # stage 3
        """ The simulation needs data for each day. This function iterates through each day in the sim period,
        checks if the data is already stored locally, and if not it fetches it from the API and stores it locally.
        """
        # Check what dates are missing
        missing_dates = []
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            if self.data_store.check_wind_data_exists_locally(zone, daystring):
                continue
            else:
                missing_dates.append(daystring)
        
        # Ensure the needed data is fetched and stored locally
        self.data_store.fetch_and_store_wind_data(zone, missing_dates)

        # Load all data from local storage
        wind_data = {}
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            wind_data[daystring] = self.data_store.load_wind_data_from_local_storage(zone, daystring)

        return wind_data

    def _get_wind_forecast(self): # stage 2
        """ In each price zone, fetch the wind forecast from the prior day.
        The forecast comes in the form of 50 ensembles and the average of them.
        The forecast is made a day before, in time for the DA auction.
        Each ensemble is a numpy array with 96 time steps for the day. As is the average of the ensembles.
        """
        price_zones = self.data_config.get("wind", {}).get("price_zones", [])
        wind_forecast = {}
        for zone in price_zones:
            wind_forecast[zone] = self._get_wind_forecast_for_zone(zone)
        return wind_forecast
    
    def _get_wind_forecast_for_zone(self, zone: str): # stage 3
        """ In each time zone, fetch the forecast data for the day.
        """
        # Check what dates are missing
        missing_dates = []
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            if self.data_store.check_wind_forecast_exists_locally(zone, daystring):
                continue
            else:
                missing_dates.append(daystring)
        
        # Ensure the needed data is fetched and stored locally
        self.data_store.fetch_and_store_wind_forecast(zone, missing_dates)

        # Load all data from local storage
        wind_forecast = {}
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            wind_forecast[daystring] = self.data_store.load_wind_forecast_from_local_storage(zone, daystring)

        return wind_forecast

    def _get_zone_capacity(self): # stage 2
        """ Get the maximum installed capacity for each zone from the environment config.
        
        Returns a dictionary with zone names as keys and capacity values (in MW) as values.
        """
        zone_capacity = self.environment_config.get("max_installed_capacity_by_zone_mw", {})
        return zone_capacity

    ########### HYDRO ############
    
    def _load_hydro_data(self):
        """ Dictionary with hydro data. For now, hydrological balance is the only hydro data we use.
        Hydro data dictionary structure:
            * "hydro_balance": stage 1
                * "no1", "no2": stage 2
                    * "2025-01-01": stage 3
                        * numpy array with 96 time steps for the day: stage 4
        """
        data = {}
        data["hydro_balance"] = {}
        for zone in self.data_config.get("hydro", {}).get("price_zones", []):
            data["hydro_balance"][zone] = self._get_hydro_balance_for_zone(zone)

        return data
    
    def _get_hydro_balance_for_zone(self, zone: str):
        """ Fetch hydro balance data for the given zone and day.
        The data is fetched, stored locally if not already stored, and loaded from local storage if already stored.
        The data is returned as a dictionary with date strings as keys and numpy arrays as values.
        """
        # Check what dates are missing
        missing_dates = []
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            if self.data_store.check_hydro_balance_exists_locally(zone, daystring):
                continue
            else:
                missing_dates.append(daystring)
        
        # Ensure the needed data is fetched and stored locally
        self.data_store.fetch_and_store_hydro_balance(zone, missing_dates)

        # Load all data from local storage
        hydro_balance_data = {}
        for day in pd.date_range(self.start_date, self.end_date):
            daystring = day.strftime("%Y-%m-%d")
            hydro_balance_data[daystring] = self.data_store.load_hydro_balance_from_local_storage(zone, daystring)

        return hydro_balance_data