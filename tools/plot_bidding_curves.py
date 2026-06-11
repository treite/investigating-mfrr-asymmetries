"""Plot the three hydro supply (bidding) curve shapes used in the thesis.

Illustrative figure for the bidding-curves discussion: shows the convex
default (gamma = 0.33), the linear shape (gamma = 1.0) used in case 9, and
the concave alternative (gamma = 3.0) used in case 8.

Curve definition (utils/classes/hydro_agent.py): for a normalised price
u = (p - p_min) / (p_max - p_min) in [0, 1], the offered quantity is
    q(u) = capacity * u ** curve_exponent,
with the price band p in [water_value - elasticity_range, water_value].

Usage:
    python tools/plot_bidding_curves.py
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "results" / "no3" / "curve_exponent_sweep" / "bidding_curve_shapes.png"

# Hydro parameters that match the simulated setup.
CAPACITY = 300.0          # MW
ELASTICITY_RANGE = 40.0   # NOK/MWh band below the water value

# Only the three exponents that are actually used by simulation cases.
CURVES = [
    (0.33, "convex (γ = 0.33)",  "tab:blue", "-"),
    (1.0,  "linear (γ = 1.0)",   "tab:gray", "--"),
    (3.0,  "concave (γ = 3.0)",  "tab:red",  "-"),
]


def main():
    u = np.linspace(0.0, 1.0, 400)
    # Price offset relative to the water value: 0 at the water value (top of
    # the band), -ELASTICITY_RANGE at the bottom.
    price_offset = -ELASTICITY_RANGE * (1.0 - u)

    fig, ax = plt.subplots(figsize=(8, 6))
    for exp, label, color, linestyle in CURVES:
        q = CAPACITY * u ** exp
        ax.plot(q, price_offset, color=color, linewidth=3.0,
                linestyle=linestyle, label=label)

    ax.axhline(0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
    ax.text(CAPACITY * 0.995, 0.6, "water value", ha="right", va="bottom",
            fontsize=9, color="black", alpha=0.7)

    ax.set_xlabel("Offered quantity (MW)")
    ax.set_ylabel("Bid price relative to water value (NOK/MWh)")
    ax.set_title("Hydro supply-curve shapes used in this work")
    ax.set_xlim(0, CAPACITY)
    ax.set_ylim(-ELASTICITY_RANGE * 1.02, 2.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=10, framealpha=0.9)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=130, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
