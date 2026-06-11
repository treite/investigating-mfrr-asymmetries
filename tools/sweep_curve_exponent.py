"""Sweep the hydro supply-curve exponent and map the balancing-price premium.

Discussion experiment: case 3 uses a convex hydro curve (exponent 0.33). The
flipped-curve case uses concave (3.0). This sweep runs a log-symmetric set of
exponents around the linear case (1.0) to test whether flipping the curve
mirrors the premium (sign reversal) or merely dampens its magnitude.

New exponents are simulated here; the two endpoints already on disk
(0.33 = case 3, 3.0 = flipped_bidding_curve) are read from their pickles so we
don't re-run them.

Usage:
    python tools/sweep_curve_exponent.py
"""

import sys
import pickle
from pathlib import Path

import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.classes.simulation import Simulation  # noqa: E402

TEMPLATE = ROOT / "simulation_yamls" / "10_flipped_bidding_curve.yaml"
SWEEP_DIR = ROOT / "simulation_yamls" / "sweep"
OUT_DIR = ROOT / "data" / "results" / "no3" / "curve_exponent_sweep"

# Exponents to simulate now (log-symmetric around 1.0).
NEW_EXPONENTS = [0.2, 0.5, 1.0, 2.0, 5.0]

# Endpoints already on disk: exponent -> results.pkl path.
EXISTING = {
    0.33: ROOT / "data" / "results" / "no3" / "case3_rl_vs_fixed" / "results.pkl",
    3.0: ROOT / "data" / "results" / "no3" / "flipped_bidding_curve" / "results.pkl",
}


def premium_stats(run):
    """Per-day premium = mean(balancing) - mean(spot), summarised."""
    sd = getattr(run, "spot_prices", {})
    bd = getattr(run, "balancing_prices", {})
    days = sorted(set(sd) & set(bd))
    prem = np.array([float(np.mean(bd[d])) - float(np.mean(sd[d])) for d in days])
    pos, neg = prem > 0, prem < 0
    return {
        "mean": float(prem.mean()),
        "mean_pos": float(prem[pos].mean()) if pos.any() else 0.0,
        "mean_neg": float(prem[neg].mean()) if neg.any() else 0.0,
        "pct_pos": float(100.0 * pos.mean()),
        "pct_neg": float(100.0 * neg.mean()),
    }


def run_exponent(exp):
    cfg = yaml.safe_load(TEMPLATE.read_text())
    name = f"sweep_exp_{str(exp).replace('.', 'p')}"
    cfg["sim_specs"]["name"] = name
    cfg["agents"]["hydro"]["curve_exponent"] = exp
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    path = SWEEP_DIR / f"{name}.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False))
    sim = Simulation(path)
    sim.run_simulation()
    return premium_stats(sim.results[0])


def load_existing(pkl_path):
    with open(pkl_path, "rb") as f:
        runs = pickle.load(f)
    return premium_stats(runs[0])


def main():
    stats = {}
    for exp, pkl in EXISTING.items():
        print(f"[load] exponent {exp} from {pkl.name}", flush=True)
        stats[exp] = load_existing(pkl)
        print(f"       {stats[exp]}", flush=True)

    for exp in NEW_EXPONENTS:
        print(f"[run ] exponent {exp}", flush=True)
        stats[exp] = run_exponent(exp)
        print(f"       {stats[exp]}", flush=True)

    exps = sorted(stats)
    print("\n=== curve_exponent sweep: balancing premium ===")
    print(f"{'exp':>6} | {'mean':>8} | {'mean_pos':>8} | {'mean_neg':>8} | {'pct_pos':>7} | {'pct_neg':>7}")
    for e in exps:
        s = stats[e]
        print(f"{e:>6} | {s['mean']:>8.3f} | {s['mean_pos']:>8.3f} | "
              f"{s['mean_neg']:>8.3f} | {s['pct_pos']:>6.1f}% | {s['pct_neg']:>6.1f}%")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    means = [stats[e]["mean"] for e in exps]
    pos = [stats[e]["mean_pos"] for e in exps]
    neg = [stats[e]["mean_neg"] for e in exps]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax1.axvline(1.0, color="gray", lw=0.8, ls=":", alpha=0.7)
    ax1.plot(exps, means, "o-", color="navy", lw=2)
    ax1.set_xscale("log")
    ax1.set_xticks(exps)
    ax1.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_xlabel("hydro curve_exponent (log scale; <1 convex, >1 concave)")
    ax1.set_ylabel("mean balancing premium (NOK/MWh)")
    ax1.set_title("Mean premium vs curve shape")
    ax1.grid(True, alpha=0.3)

    ax2.axhline(0, color="black", lw=0.8, ls="--", alpha=0.5)
    ax2.axvline(1.0, color="gray", lw=0.8, ls=":", alpha=0.7)
    ax2.plot(exps, pos, "o-", color="seagreen", lw=2, label="mean positive premium")
    ax2.plot(exps, neg, "o-", color="crimson", lw=2, label="mean negative premium")
    ax2.set_xscale("log")
    ax2.set_xticks(exps)
    ax2.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xlabel("hydro curve_exponent (log scale)")
    ax2.set_ylabel("premium magnitude (NOK/MWh)")
    ax2.set_title("Positive vs negative premium magnitude")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Balancing-price premium vs hydro supply-curve exponent", fontsize=14)
    fig.tight_layout()
    out = OUT_DIR / "premium_vs_exponent.png"
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"\nSummary plot saved to {out}")


if __name__ == "__main__":
    main()
