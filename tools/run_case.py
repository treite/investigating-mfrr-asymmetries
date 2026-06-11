"""Run a single simulation YAML through the existing Simulation driver.

Avoids the main.py 'run everything' loop when we only want one case
(typically for a focused A/B test).

Usage:
    python tools/run_case.py simulation_yamls/05_case3_rl_vs_fixed.yaml
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.classes.simulation import Simulation  # noqa: E402


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: python tools/run_case.py <path-to-yaml>")
        sys.exit(2)

    yaml_path = Path(sys.argv[1]).resolve()
    if not yaml_path.exists():
        print(f"YAML not found: {yaml_path}")
        sys.exit(2)

    sim = Simulation(yaml_path)
    sim.run_simulation()
    sim.store_results()


if __name__ == "__main__":
    main()
