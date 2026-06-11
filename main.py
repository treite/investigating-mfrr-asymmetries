from utils.helper_functions.main_helpers import (
    archive_stale_results,
    load_simulation_configs,
)
from utils.classes.simulation import Simulation


def main():
    sim_configs = load_simulation_configs()

    # Archive any results that don't belong to the current queue
    archive_stale_results(sim_configs)

    for f in sim_configs:
        sim = Simulation(f)
        sim.run_simulation()
        sim.store_results()


if __name__ == "__main__":
    main()
