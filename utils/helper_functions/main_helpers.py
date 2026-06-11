import shutil
from datetime import datetime
from pathlib import Path

import yaml


def load_simulation_configs():
    """Return a sorted list of YAML file paths from the simulation_yamls directory."""
    simulation_dir = Path(__file__).parent.parent.parent / "simulation_yamls"

    if not simulation_dir.exists():
        return []

    files = []
    for ext in ("*.yaml", "*.yml"):
        files.extend(sorted(simulation_dir.glob(ext)))

    return files


def get_queued_sim_names(yaml_paths) -> set[str]:
    """Parse each YAML path and return the set of sim_specs.name values."""
    names = set()
    for path in yaml_paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            name = cfg.get("sim_specs", {}).get("name")
            if name:
                names.add(name)
        except Exception:
            pass
    return names


def _expected_result_dirs(yaml_paths, results_root: Path) -> set[Path]:
    """Map each YAML config to the absolute path Simulation would write to.

    Mirrors `Simulation.__init__`: with sim_specs.price_zone the path is
    results_root/<price_zone>/<name>/, otherwise results_root/<name>/.
    """
    expected = set()
    for path in yaml_paths:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
        except Exception:
            continue
        sim_specs = cfg.get("sim_specs", {}) or {}
        name = sim_specs.get("name")
        if not name:
            continue
        price_zone = sim_specs.get("price_zone")
        if price_zone:
            expected.add((results_root / price_zone / name).resolve())
        else:
            expected.add((results_root / name).resolve())
    return expected


def archive_stale_results(yaml_paths) -> None:
    """Move any result directory not produced by a current YAML into historic/.

    A result directory is any dir under data/results/ that contains a results.pkl
    (this matches what Simulation writes). Directories inside data/results/historic/
    are never considered stale. Empty parent dirs are cleaned up after moves.
    """
    results_root = (Path(__file__).parent.parent.parent / "data" / "results").resolve()
    historic_root = results_root / "historic"

    if not results_root.exists():
        return

    expected = _expected_result_dirs(yaml_paths, results_root)

    stale_dirs = []
    for pkl in results_root.rglob("results.pkl"):
        sim_dir = pkl.parent.resolve()
        try:
            sim_dir.relative_to(historic_root)
            continue  # already inside historic/
        except ValueError:
            pass
        if sim_dir not in expected:
            stale_dirs.append(sim_dir)

    if not stale_dirs:
        return

    historic_root.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    parents_to_check = set()
    for sim_dir in stale_dirs:
        rel = sim_dir.relative_to(results_root)
        flat_name = "_".join(rel.parts)
        dest = historic_root / flat_name
        if dest.exists():
            dest = historic_root / f"{flat_name}_{ts}"
        shutil.move(str(sim_dir), str(dest))
        print(f"Archived stale results: {rel} → historic/{dest.name}")
        parents_to_check.add(sim_dir.parent)

    # Tidy: remove now-empty parent directories (e.g. an empty no3/ left behind
    # after its only sim was archived). Never touch results_root itself.
    for parent in sorted(parents_to_check, key=lambda p: -len(p.parts)):
        if parent == results_root or parent == historic_root:
            continue
        try:
            if not any(parent.iterdir()):
                parent.rmdir()
        except OSError:
            pass
