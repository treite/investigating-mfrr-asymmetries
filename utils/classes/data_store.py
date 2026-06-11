import numpy as np
import pandas as pd
import os
import pickle
import volue_insight_timeseries
from pathlib import Path
from utils.helper_functions.volue_insight_credentials import client_id, client_secret

class DataStore:
    """ Class for storing data used in the sim. It stores all data fetched from the API, to avoid
    calling it for the same data twice. 
    
    All data is stored in the "data/api_data_storage" directory, and each day is stored
    as a pkl file in its correct directory. The class simply checks if the pickle file for
    the given day and of the given type exists.

    If data retrieval is active, a session is started with the API. This session is stored as
    an attribute of the class, in case it is needed in subsequent steps. This is to avoid starting a new
    session for each api call.
    """
    
    def __init__(self, storage_dir="data/api_data_storage"):
        self.storage_dir = storage_dir
        os.makedirs(os.path.join(self.storage_dir, "wind", "actual"), exist_ok=True)
        os.makedirs(os.path.join(self.storage_dir, "wind", "forecast"), exist_ok=True)
        self.session = None
    
    def check_wind_data_exists_locally(self, zone: str, date: str) -> bool:
        """ Check if wind actual data for the given zone and date exists locally. """
        file_path = os.path.join(self.storage_dir, "wind", "actual", zone, f"{date}.pkl")
        return os.path.exists(file_path)
    
    def fetch_and_store_wind_data(self, zone: str, dates: list):
        """ Fetch wind actual data from API and store locally. """
        for date in dates:
            forecast_date = pd.to_datetime(date)
            wind_real = self._get_wind_real(forecast_date, zone)
            data = wind_real
            file_path = os.path.join(self.storage_dir, "wind", "actual", zone, f"{date}.pkl")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)

    def _get_wind_real(self, forecast_date, zone: str):
        date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
        issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')

        # Create session if not already created
        if self.session is None:
            self.session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)
        
        # Fetch from Volue Insight API
        curve_name = f"pro {zone.lower()} wnd mwh/h cet min15 a"
        start_date = forecast_date
        end_date = start_date + pd.Timedelta(days=1)
        start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
        end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
        data_from = start_date_utc.strftime('%Y-%m-%dT00:00Z')
        data_to = end_date_utc.strftime('%Y-%m-%dT00:00Z')
        curve = self.session.get_curve(name=curve_name)
        ts = curve.get_data(data_from=data_from, data_to=data_to)
        wind_real = ts.to_pandas()

        return wind_real.values
    
    def load_wind_data_from_local_storage(self, zone: str, date: str) -> np.ndarray:
        """ Load wind actual data from local storage. """
        file_path = os.path.join(self.storage_dir, "wind", "actual", zone, f"{date}.pkl")
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    def check_wind_forecast_exists_locally(self, zone: str, date: str) -> bool:
        """ Check if wind forecast data for the given zone and date exists locally. """
        file_path = os.path.join(self.storage_dir, "wind", "forecast", zone, f"{date}.pkl")
        return os.path.exists(file_path)

    def fetch_and_store_wind_forecast(self, zone: str, dates: list):
        """ Fetch wind forecast data from API and store locally. """
        for date in dates:
            forecast_date = pd.to_datetime(date)
            ensembles, avg = self._get_wind_forecast(forecast_date, zone)
            data = {"ensembles": ensembles, "avg": avg}
            file_path = os.path.join(self.storage_dir, "wind", "forecast", zone, f"{date}.pkl")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'wb') as f:
                pickle.dump(data, f)

    def load_wind_forecast_from_local_storage(self, zone: str, date: str) -> dict:
        """ Load wind forecast data from local storage. """
        file_path = os.path.join(self.storage_dir, "wind", "forecast", zone, f"{date}.pkl")
        with open(file_path, 'rb') as f:
            return pickle.load(f)
        
    def _get_wind_forecast(self, forecast_date, zone: str):
        """ Fetch wind forecast data from API. This is used if the data is not already stored locally.
        """
        date_utc = forecast_date.tz_convert('UTC') if getattr(forecast_date, 'tz', None) is not None else forecast_date.tz_localize('UTC')
        issue_date_str = (date_utc-pd.Timedelta(days=1)).strftime('%Y-%m-%dT%H:%M')

        # Create session if not already created
        if self.session is None:
            self.session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)

        # Fetch from Volue Insight API
        curve_name = f"pro {zone.lower()} wnd ec00ens mwh/h cet min15 f"
        curve = self.session.get_curve(name=curve_name)
        tags = curve.get_tags()

        ensemble = pd.DataFrame()
        for tag in tags:
            data = curve.get_instance(issue_date=issue_date_str, tag=tag)
            ensemble = pd.concat([ensemble, data.to_pandas()], axis=1)
        ensemble.columns = tags

        # Clip ensemble dataframe to the day after issue date, as the forecast is for that day
        start_date = date_utc
        end_date = start_date + pd.Timedelta(days=1)
        start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
        end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
        ensemble = ensemble[(ensemble.index >= start_date_utc) & (ensemble.index < end_date_utc)]

        ensembles = {col: ensemble[col].values for col in ensemble.columns if col != "Avg"}
        avg = ensemble["Avg"].values

        return ensembles, avg
    
    def check_hydro_balance_exists_locally(self, zone: str, daystring: str) -> bool:
        """ Check if hydro balance data for the given zone and date exists locally. """
        file_path = os.path.join(self.storage_dir, "hydro", "hydro_balance", zone, f"{daystring}.pkl")
        return os.path.exists(file_path)

    def fetch_and_store_hydro_balance(self, zone: str, missing_dates: list):
        """ Fetch hydro balance data from API and store locally.
        """
        for daystring in missing_dates:
            hydro_balance = self._get_hydro_balance(zone, daystring)
            file_path = os.path.join(self.storage_dir, "hydro", "hydro_balance", zone, f"{daystring}.pkl")
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'wb') as f:
                pickle.dump(hydro_balance, f)
    
    def load_hydro_balance_from_local_storage(self, zone: str, daystring: str) -> np.ndarray:
        """ Load hydro balance data from local storage. """
        file_path = os.path.join(self.storage_dir, "hydro", "hydro_balance", zone, f"{daystring}.pkl")
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    
    def _get_hydro_balance(self, zone: str, daystring: str) -> np.ndarray:
        """ Fetch hydro balance data from API. This is used if the data is not already stored locally.
        """
        date_utc = pd.to_datetime(daystring).tz_localize('UTC')
        issue_date_str = date_utc.strftime('%Y-%m-%dT%H:%M')
        if self.session is None:
            self.session = volue_insight_timeseries.Session(client_id=client_id, client_secret=client_secret)

        curve_name = f"res {zone.lower()} hydro bal gwh cet h af"
        start_date = date_utc
        end_date = start_date + pd.Timedelta(days=1)
        start_date_utc = start_date.tz_convert('UTC') if start_date.tz is not None else start_date.tz_localize('UTC')
        end_date_utc = end_date.tz_convert('UTC') if end_date.tz is not None else end_date.tz_localize('UTC')
        data_from = start_date_utc.strftime('%Y-%m-%dT00:00Z')
        data_to = end_date_utc.strftime('%Y-%m-%dT00:00Z')
        curve = self.session.get_curve(name=curve_name)
        ts = curve.get_data(data_from=data_from, data_to=data_to)
        hydro_balance = ts.to_pandas()

        return hydro_balance.values


