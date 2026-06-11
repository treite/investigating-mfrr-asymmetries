"""Re-render plots from existing results.pkl + config.yaml directories.

Skips simulation entirely. Pass one or more result directories on the
command line, or omit args to default to the four no3 case dirs.
"""

import pickle
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.classes.results import Results  # noqa: E402


DEFAULT_DIRS = [
    ROOT / "data" / "results" / "no3" / "case1_forecast_quality",
    ROOT / "data" / "results" / "no3" / "case2_forecast_bias_high",
    ROOT / "data" / "results" / "no3" / "case2_forecast_bias_low",
    ROOT / "data" / "results" / "no3" / "case2_forecast_bias_none",
    ROOT / "data" / "results" / "no3" / "case3_rl_vs_fixed",
    ROOT / "data" / "results" / "no3" / "case4_wind_dominance",
    ROOT / "data" / "results" / "no3" / "case5_weather_persistence",
    ROOT / "data" / "results" / "no3" / "case6_strategy_step",
    ROOT / "data" / "results" / "no3" / "case7_strategy_step_early",
]


def replot(results_dir: Path) -> None:
    pkl = results_dir / "results.pkl"
    cfg = results_dir / "config.yaml"
    if not pkl.exists() or not cfg.exists():
        print(f"SKIP {results_dir}: missing pickle or config")
        return

    with pkl.open("rb") as fh:
        results = pickle.load(fh)
    with cfg.open("r") as fh:
        config = yaml.safe_load(fh)

    print(f"\n=== {results_dir.name} ===")
    res = Results(results_dir, results, config)
    res.plots_dir.mkdir(parents=True, exist_ok=True)
    res._generate_plots()


def main() -> None:
    if len(sys.argv) > 1:
        targets = [Path(a).resolve() for a in sys.argv[1:]]
    else:
        targets = DEFAULT_DIRS
    for d in targets:
        replot(d)


if __name__ == "__main__":
    main()
