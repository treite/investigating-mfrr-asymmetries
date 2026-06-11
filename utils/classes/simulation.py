from copyreg import pickle
import shutil
import yaml
import pickle
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
from utils.classes.run import Run
from utils.classes.results import Results



class Simulation:
    def __init__(self, config_yaml_path: Path):
        self.config = self._load_config(config_yaml_path)
        # -
        self.name = self.config["sim_specs"]["name"]
        self.n_runs = self.config["sim_specs"]["runs"]
        self.force_recompute = self.config["sim_specs"]["force_recompute"]
        self.recompute_results = self.config["sim_specs"]["recompute_results"]
        # - 
        self.results_root = Path(__file__).parent.parent.parent / "data" / "results"
        price_zone = self.config["sim_specs"].get("price_zone")
        if price_zone:
            self.simulation_results_dir = self.results_root / price_zone / self.name
        else:
            self.simulation_results_dir = self.results_root / self.name
        self.results = None


    def run_simulation1(self):
        if self.simulation_results_dir.exists() and not self.force_recompute:
            print(f"Skipping {self.name}: results already exist and force_recompute is false")
            self.results = pickle.load((self.simulation_results_dir / "results.pkl").open("rb"))
            return None

        run_count = max(1, self.n_runs)
        max_parallel_workers = min(run_count, 6) # can change '6' to cpu_count(), but for Apple M3 Pro 6 seems to be a good maximum

        with ProcessPoolExecutor(max_workers=max_parallel_workers) as pool:
            results = list(pool.map(self._execute_single_run, repeat(self.config, run_count), range(run_count)))

        self.results = results
        return results
    
    def run_simulation(self):
        # Skip if results already exist and we are not forcing recompute
        if self.simulation_results_dir.exists() and not self.force_recompute:
            print(f"Skipping {self.name}: results already exist and force_recompute is false")
            self.results = pickle.load((self.simulation_results_dir / "results.pkl").open("rb"))
            return self.results

        # Run a single simulation
        result = self._execute_single_run(self.config, run_index=0)

        # Store in list format if other code expects a list
        self.results = [result]
        return self.results

    
    def store_results(self):
        # Check if the results directory exists and if we should skip recomputation
        if self.simulation_results_dir.exists() and not self.recompute_results:
            return
        
        # Check if the results root directory exists
        self.results_root.mkdir(parents=True, exist_ok=True)

        # If we want to force recomutation, we clear the existing files to make way for new ones
        if self.simulation_results_dir.exists() and self.recompute_results:
            shutil.rmtree(self.simulation_results_dir)

        # Make the directory
        self.simulation_results_dir.mkdir(parents=True, exist_ok=True)

        # Initiate results object to handle storing results in the directory
        res = Results(self.simulation_results_dir, self.results, self.config)
        res.store_results()


    def _load_config(self, yaml_path: Path) -> dict:
        """Load and parse a YAML config file and return the parsed dictionary.

        Args:
            yaml_path: Path pointing to a YAML file.

        Returns:
            The Python dictionary produced by parsing the YAML file.
        """
        try:
            with yaml_path.open("r", encoding="utf-8") as fh:
                config = yaml.safe_load(fh)

        except Exception as exc:
            raise RuntimeError(f"Failed to load YAML config {yaml_path}: {exc}") from exc

        return config
    
    def _execute_single_run(self, base_config: dict, run_index: int) -> dict:
        isolated_config = deepcopy(base_config)
        isolated_config["run_index"] = run_index

        rollout_days = isolated_config.get("sim_specs", {}).get("rollout_days", 32)

        run = Run(isolated_config)
        run.execute(rollout_days=rollout_days)
        return run
