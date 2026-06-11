import pickle
import yaml
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


# Font sizes used by report-bound standalone figures (own_fig=True paths).
# The dashboard subplots keep their existing small sizing via the `small` branches.
_REPORT_FONTS = {
    "title": 18,
    "label": 14,
    "tick": 12,
    "legend": 12,
    "annot": 13,
}


class Results:
    def __init__(self, results_dir: Path, results, config: dict):
        """Initialize the Results handler.
        
        Args:
            results_dir: Path to the directory where results will be stored
            results: The results data to store
            config: The configuration dictionary
        """
        self.results_dir = results_dir
        self.results = results
        self.config = config
        self.plots_dir = self.results_dir / "plots"
        
    
    def store_results(self):
        """Store the results to disk, including config, pickle, and the dashboard."""
        import shutil

        # Wipe any stale plot artefacts from earlier runs so plots/ contains
        # only the current dashboard.
        if self.plots_dir.exists():
            shutil.rmtree(self.plots_dir)
        self.plots_dir.mkdir(parents=True, exist_ok=True)

        self._store_config()
        self._store_pickle()
        self._generate_plots()
    
    def _store_config(self):
        """Store a copy of the configuration file."""
        config_file = self.results_dir / "config.yaml"
        with config_file.open("w") as fh:
            yaml.dump(self.config, fh, default_flow_style=False)
    
    def _store_pickle(self):
        """Store the results as a pickle file."""
        results_file = self.results_dir / "results.pkl"
        with results_file.open("wb") as fh:
            pickle.dump(self.results, fh)
    
    def _generate_plots(self):
        # Headline dashboard plus the RL diagnostic plots needed to tell
        # hard policy collapse apart from a near-uniform "no learning" policy.
        self._plot_dashboard()
        self._plot_rl_action_distribution()
        self._plot_rl_action_concentration()
        self._plot_rl_update_metrics()
        self._plot_rl_reward_learning_curve()
    
    def _plot_spot_price_histogram(self, ax=None):
        """Overlapping histogram of DA spot prices and balancing prices for comparison."""
        try:
            own_fig = ax is None
            small = not own_fig

            spot_prices = []
            balancing_prices = []

            if isinstance(self.results, list):
                for run in self.results:
                    for attr, target in [("spot_prices", spot_prices),
                                         ("balancing_prices", balancing_prices)]:
                        prices_dict = getattr(run, attr, {})
                        if isinstance(prices_dict, dict):
                            for prices in prices_dict.values():
                                if isinstance(prices, np.ndarray):
                                    target.extend(prices.flatten().tolist())
                                elif isinstance(prices, list):
                                    target.extend(prices)

            if not spot_prices:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: No spot prices found in results")
                return

            # Shared bin edges so the two histograms are directly comparable
            all_vals = spot_prices + balancing_prices
            bins = np.linspace(np.percentile(all_vals, 1), np.percentile(all_vals, 99), 60)

            if own_fig:
                fig, ax = plt.subplots(figsize=(11, 6))
            ax.hist(spot_prices, bins=bins, alpha=0.6, color="steelblue",
                    label="DA spot price", edgecolor="none")
            if balancing_prices:
                ax.hist(balancing_prices, bins=bins, alpha=0.5, color="tomato",
                        label="Balancing price", edgecolor="none")

            ax.set_xlabel("Price (NOK/MWh)", fontsize=_REPORT_FONTS["label"])
            ax.set_ylabel("Frequency", fontsize=_REPORT_FONTS["label"])
            ax.set_title("Price Distribution — DA Spot vs Balancing",
                         fontsize=_REPORT_FONTS["title"])
            ax.legend(fontsize=_REPORT_FONTS["legend"])
            ax.tick_params(labelsize=_REPORT_FONTS["tick"])
            ax.grid(True, alpha=0.3)

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "spot_price_histogram.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Spot price histogram saved to {plot_file}")

        except Exception as e:
            print(f"Error generating spot price histogram: {e}")
    
    def _plot_duration_curve(self, ax=None):
        """Duration curve of spot prices AND balancing prices on the same axes for comparison."""
        try:
            own_fig = ax is None
            small = not own_fig

            spot_prices = []
            balancing_prices = []

            if isinstance(self.results, list):
                for run in self.results:
                    for attr, target in [("spot_prices", spot_prices),
                                         ("balancing_prices", balancing_prices)]:
                        prices_dict = getattr(run, attr, {})
                        if isinstance(prices_dict, dict):
                            for prices in prices_dict.values():
                                if isinstance(prices, np.ndarray):
                                    target.extend(prices.flatten().tolist())
                                elif isinstance(prices, list):
                                    target.extend(prices)

            if not spot_prices:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: No spot prices found in results")
                return

            sorted_spot = sorted(spot_prices, reverse=True)
            x_spot = range(len(sorted_spot))

            if own_fig:
                fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(x_spot, sorted_spot, linewidth=1.5, color="steelblue", label="DA spot price")
            ax.fill_between(x_spot, sorted_spot, alpha=0.2, color="steelblue")

            if balancing_prices:
                sorted_bal = sorted(balancing_prices, reverse=True)
                x_bal = range(len(sorted_bal))
                ax.plot(x_bal, sorted_bal, linewidth=1.5, color="tomato", label="Balancing price")
                ax.fill_between(x_bal, sorted_bal, alpha=0.15, color="tomato")

            ax.set_xlabel("Time steps (sorted)", fontsize=8 if small else None)
            ax.set_ylabel("Price (NOK/MWh)", fontsize=8 if small else None)
            ax.set_title("Duration Curve — DA Spot vs Balancing", fontsize=10 if small else None)
            ax.legend(fontsize=7 if small else 9)
            ax.tick_params(labelsize=8 if small else 10)
            ax.grid(True, alpha=0.3)

            if own_fig:
                plot_file = self.plots_dir / "duration_curve.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Duration curve saved to {plot_file}")

        except Exception as e:
            print(f"Error generating duration curve: {e}")
    
    def _get_sample_run_and_day(self):
        """Return (run, daystring) for a representative simulation day (75th percentile)."""
        if not isinstance(self.results, list) or not self.results:
            return None, None
        run = self.results[0]
        days = sorted(getattr(run, "spot_prices", {}).keys())
        if not days:
            return None, None
        sample_day = days[min(int(len(days) * 0.75), len(days) - 1)]
        return run, sample_day

    def _plot_sample_auction(self):
        """Supply/demand staircase for the single time slot whose clearing price is
        closest to the daily median — shows which agent provides which slice of supply."""
        try:
            run, sample_day = self._get_sample_run_and_day()
            if run is None:
                return

            market_context = run._build_market_context(sample_day)
            bidding_curves = run.agents.create_bidding_curves(
                run.data, sample_day, market_context=market_context
            )

            agents_dict = run.agents.agents
            day_prices   = run.spot_prices[sample_day]
            median_price = float(np.median(day_prices))
            sample_ts    = int(np.argmin(np.abs(day_prices - median_price)))
            ts_str       = f"{sample_ts // 4:02d}:{(sample_ts % 4) * 15:02d}"

            producer_keys = [k for k in bidding_curves
                             if getattr(agents_dict[k], "agent_type", "producer") == "producer"]
            consumer_keys = [k for k in bidding_curves
                             if getattr(agents_dict[k], "agent_type", "producer") == "consumer"]

            # Build incremental supply offers (ascending price)
            supply_offers = []
            for ak in producer_keys:
                prev = 0.0
                for price, cum_qty in sorted(bidding_curves[ak][sample_ts].items(),
                                             key=lambda x: float(x[0])):
                    price, cum_qty = float(price), float(cum_qty)
                    if cum_qty > prev:
                        supply_offers.append((price, cum_qty - prev, ak))
                        prev = cum_qty
            supply_offers.sort(key=lambda x: x[0])

            clearing_price = float(day_prices[sample_ts])

            fig, ax = plt.subplots(figsize=(11, 7))
            tab10 = plt.cm.tab10.colors
            agent_color = {}
            legend_handles = {}
            ci = 0

            def _color(key, label, linestyle="-"):
                nonlocal ci
                if key not in agent_color:
                    agent_color[key] = tab10[ci % 10]
                    legend_handles[key] = plt.Line2D(
                        [], [], color=agent_color[key], linewidth=3,
                        linestyle=linestyle, label=label
                    )
                    ci += 1
                return agent_color[key]

            # Supply staircase (colored per agent)
            cum = 0.0
            prev_p = None
            for price, qty, ak in supply_offers:
                c = _color(ak, agents_dict[ak].name)
                if prev_p is not None and abs(prev_p - price) > 1e-6:
                    ax.plot([cum, cum], [prev_p, price], color="#aaaaaa", linewidth=0.8)
                ax.plot([cum, cum + qty], [price, price], color=c, linewidth=3)
                prev_p = price
                cum += qty

            # Demand: vertical line at each consumer's base demand for this slot.
            for ak in consumer_keys:
                base = float(max(bidding_curves[ak][sample_ts].values()))
                c = _color(ak, agents_dict[ak].name, linestyle="--")
                ax.axvline(x=base, color=c, linewidth=2.5, linestyle="--")

            # Clearing price marker
            ax.axhline(y=clearing_price, color="black", linewidth=1.5, linestyle=":")
            ax.annotate(f"  {clearing_price:.1f} NOK/MWh",
                        xy=(0, clearing_price), fontsize=9, va="bottom")

            # Y-axis: show range around the clearing action, clip extreme consumer/scarcity prices
            all_prices = [p for p, _, _ in supply_offers]
            p_lo = max((min(all_prices) - 20) if all_prices else -50, -100)
            p_hi = min(clearing_price + 150, 500)
            ax.set_ylim(p_lo, p_hi)

            ax.set_xlabel("Quantity (MW)")
            ax.set_ylabel("Price (NOK/MWh)")
            ax.set_title(f"Market Clearing — {sample_day}  @  {ts_str}")
            ax.legend(handles=list(legend_handles.values()), loc="upper left", fontsize=9)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()

            plot_file = self.plots_dir / "sample_auction.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Sample auction plot saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating sample auction plot: {e}")
            traceback.print_exc()

    def _plot_sample_day_profiles(self):
        """Two-panel figure for the same sample day:
          Top   : stacked dispatch MW per producer + consumer demand line,
                  spot price on secondary y-axis.
          Bottom: spot price vs balancing price over the 96 quarter-hour slots.
        """
        try:
            run, sample_day = self._get_sample_run_and_day()
            if run is None:
                return

            agents_dict = run.agents.agents
            spot = np.asarray(run.spot_prices.get(sample_day, np.zeros(96)), dtype=float)
            bal  = np.asarray(run.balancing_prices.get(sample_day, np.zeros(96)), dtype=float)
            t    = np.arange(96)

            fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
            tab10 = plt.cm.tab10.colors
            ci = 0

            # --- Top: dispatch stack ---
            ax_top  = axes[0]
            ax_p    = ax_top.twinx()

            bottom = np.zeros(96)
            for ak, agent in agents_dict.items():
                if getattr(agent, "agent_type", "producer") != "producer":
                    continue
                sched = np.asarray(agent.DA_schedule.get(sample_day, np.zeros(96)), dtype=float)
                ax_top.fill_between(t, bottom, bottom + sched,
                                    step="mid", label=agent.name,
                                    color=tab10[ci % 10], alpha=0.75)
                bottom += sched
                ci += 1

            for ak, agent in agents_dict.items():
                if getattr(agent, "agent_type", "producer") != "consumer":
                    continue
                sched = np.asarray(agent.DA_schedule.get(sample_day, np.zeros(96)), dtype=float)
                ax_top.step(t, sched, where="mid", color="black",
                            linewidth=2, linestyle="--", label=f"{agent.name} (demand)")

            ax_p.step(t, spot, where="mid", color="navy", linewidth=1.5, label="Spot price")
            ax_p.set_ylabel("Spot price (NOK/MWh)", color="navy")
            ax_p.tick_params(axis="y", labelcolor="navy")

            ax_top.set_ylabel("Dispatch (MW)")
            ax_top.set_title(f"Dispatch Stack & Prices — {sample_day}")
            h1, l1 = ax_top.get_legend_handles_labels()
            h2, l2 = ax_p.get_legend_handles_labels()
            ax_top.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9)
            ax_top.grid(True, alpha=0.3)

            # --- Bottom: spot vs balancing price ---
            ax_bot = axes[1]
            ax_bot.step(t, spot, where="mid", color="steelblue", linewidth=1.5, label="Spot (DA) price")
            ax_bot.step(t, bal,  where="mid", color="tomato",    linewidth=1.5, label="Balancing price")
            ax_bot.set_ylabel("Price (NOK/MWh)")
            ax_bot.set_title("Spot vs Balancing Prices")
            ax_bot.legend(fontsize=9)
            ax_bot.grid(True, alpha=0.3)

            # Hourly x-axis labels
            ax_bot.set_xlabel("Time of day")
            tick_pos = np.arange(0, 96, 4)
            ax_bot.set_xticks(tick_pos)
            ax_bot.set_xticklabels([f"{h:02d}:00" for h in range(24)],
                                   rotation=45, fontsize=8)

            fig.tight_layout()
            plot_file = self.plots_dir / "sample_day_profiles.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Sample day profiles saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating sample day profiles: {e}")
            traceback.print_exc()

    def _plot_balancing_duration_curve(self):
        """Duration curve of balancing prices — same format as the spot price duration curve."""
        try:
            balancing_prices = []
            if isinstance(self.results, list):
                for run in self.results:
                    bal_dict = getattr(run, "balancing_prices", {})
                    if isinstance(bal_dict, dict):
                        for prices in bal_dict.values():
                            if isinstance(prices, np.ndarray):
                                balancing_prices.extend(prices.flatten().tolist())
                            elif isinstance(prices, list):
                                balancing_prices.extend(prices)

            if not balancing_prices:
                print("Warning: No balancing prices found; skipping balancing duration curve.")
                return

            sorted_prices = sorted(balancing_prices, reverse=True)

            fig, ax = plt.subplots(figsize=(12, 6))
            ax.plot(range(len(sorted_prices)), sorted_prices, linewidth=1.5, color="tomato")
            ax.fill_between(range(len(sorted_prices)), sorted_prices, alpha=0.25, color="tomato")
            ax.set_xlabel("Hours")
            ax.set_ylabel("Balancing Price (NOK/MWh)")
            ax.set_title("Duration Curve — Balancing Prices")
            ax.grid(True, alpha=0.3)

            plot_file = self.plots_dir / "balancing_duration_curve.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Balancing duration curve saved to {plot_file}")

        except Exception as e:
            print(f"Error generating balancing duration curve: {e}")

    def _plot_strategy_wind_plot(self):
        """
        Create a violin plot of strategy distributions per agent for each wind strength (0-9),
        and overlay the expected value (mean) for each (wind, agent).

        - One violin per agent at each x tick (0–9).
        - Colors are consistent per agent across calls by persisting palette on `self`.
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            import pandas as pd
            import seaborn as sns

            # --------- Collect data into a tidy DataFrame ---------
            rows = []
            if isinstance(self.results, list):
                for run in self.results:
                    agents_container = getattr(run, 'agents', None)
                    if agents_container is None:
                        continue
                    agents_dict = getattr(agents_container, 'agents', None)
                    if not isinstance(agents_dict, dict):
                        continue

                    for agent in agents_dict.values():
                        strategy_logs = getattr(agent, 'strategy_logs', None)
                        if not isinstance(strategy_logs, dict):
                            continue

                        agent_name = getattr(agent, 'name', f'Agent_{id(agent)}')

                        for _, tuples_list in strategy_logs.items():
                            if not isinstance(tuples_list, (list, tuple)):
                                continue

                            for t in tuples_list:
                                # Expect tuples like (strategy, wind_strength, ...)
                                if isinstance(t, (list, tuple)) and len(t) >= 2:
                                    strategy_val, wind_val = t[0], t[1]
                                    try:
                                        wind_int = int(wind_val)
                                        if 0 <= wind_int <= 9:
                                            rows.append({
                                                'wind': wind_int,
                                                'strategy': float(strategy_val),
                                                'agent': str(agent_name),
                                            })
                                    except (ValueError, TypeError):
                                        # Skip malformed entries
                                        continue

            if not rows:
                print("Warning: No valid (strategy, wind) logs found; skipping plot.")
                return

            df = pd.DataFrame(rows)

            # --------- Stable color palette per agent ---------
            agents = sorted(df['agent'].unique())
            n_agents = len(agents)

            # Reuse a persistent palette map if already set on self (keeps colors consistent across calls)
            existing_palette = getattr(self, '_agent_palette', {})
            palette_map = dict(existing_palette)  # shallow copy

            # Build a base palette long enough for all agents
            if n_agents <= 10:
                base_colors = sns.color_palette('tab10', n_colors=10)
            elif n_agents <= 20:
                base_colors = sns.color_palette('tab20', n_colors=20)
            else:
                # 'husl' gives distinct hues for many categories
                base_colors = sns.color_palette('husl', n_colors=n_agents)

            # Assign colors to any new agents deterministically by sorted name
            used = {tuple(c) for c in palette_map.values()}
            color_iter = iter(base_colors)

            for a in agents:
                if a not in palette_map:
                    c = next(color_iter, None)
                    # Skip any colors already used (in case we're reusing a previous map)
                    while c is not None and tuple(c) in used:
                        c = next(color_iter, None)
                    if c is None:
                        # Fallback if we ran out
                        c = sns.color_palette('husl', n_colors=1)[0]
                    palette_map[a] = c
                    used.add(tuple(c))

            # Persist the palette for future calls
            self._agent_palette = palette_map

            # --------- Plot: violins + expected value ---------
            sns.set(style="whitegrid")
            fig, ax = plt.subplots(figsize=(14, 8))

            # Violin plots (one per agent per wind, side-by-side via dodge=True)
            sns.violinplot(
                data=df, x='wind', y='strategy', hue='agent',
                palette=palette_map, cut=0, inner=None, scale='width',
                dodge=True, ax=ax
            )

            # Compute expected value (mean) for each (wind, agent)
            means = (
                df.groupby(['wind', 'agent'], as_index=False)['strategy']
                .mean()
                .rename(columns={'strategy': 'mean_strategy'})
            )

            # Overlay means as diamonds aligned with the dodged violins.
            # We place them manually to guarantee alignment with category positions.
            # Category width ~0.8; split evenly across n_agents.
            agent_index = {a: i for i, a in enumerate(agents)}
            width = 0.8 / max(n_agents, 1)  # per-agent horizontal allocation

            for row in means.itertuples(index=False):
                wind = row.wind
                agent = row.agent
                mean_y = row.mean_strategy
                j = agent_index[agent]
                # Center the group around the integer tick at 'wind'
                x = wind + (j - (n_agents - 1) / 2) * width
                ax.scatter(
                    [x], [mean_y],
                    marker='D', s=48,
                    color=palette_map[agent],
                    edgecolors='black', linewidths=0.6,
                    zorder=3, label=None
                )

            # --------- Labels, legend, and saving ---------
            # --------- Labels, legend, and saving ---------
            ax.set_title('Strategy vs Wind Speed (Violin per Agent) with Expected Values', pad=12)
            ax.set_xlabel('Wind speed (%)')
            ax.set_ylabel('Strategy')

            # Wind is 0..9 -> label as 0..100 (%)
            ax.set_xticks(np.arange(0, 10, 1))
            ax.set_xticklabels([f"{v:.0f}" for v in np.linspace(0, 100, 10)])

            # Strategy axis scaling
            ax.set_ylim(0, 2)

            ax.grid(True, axis='y', alpha=0.3)

            # Clean legend: one entry per agent, placed outside
            handles, labels = ax.get_legend_handles_labels()
            by_label = dict(zip(labels, handles))
            ax.legend(by_label.values(), by_label.keys(), title='Agent',
                    bbox_to_anchor=(1.02, 1), loc='upper left', borderaxespad=0.)

            fig.tight_layout()
            plot_file = self.plots_dir / "strategy_wind_violin.png"
            fig.savefig(plot_file, dpi=300, bbox_inches='tight')
            plt.close(fig)

            print(f"Strategy wind plot saved to {plot_file}")

        except ImportError as e:
            print(f"Warning: required plotting libraries missing ({e}); skipping plot.")
        except Exception as e:
            print(f"Error generating strategy wind plot: {e}")

    def _plot_experience_bank_surfaces(self):
        """
        For each agent that has an attribute `experience_bank` which unpacks into
        (number_of_experiences_grid, value_grid, smoothed_value_grid), create 3D
        surface plots and save them into plots/experience_bank/.

        Output filenames:
        - number_of_experiences_AGENTNAME.png
        - value_AGENTNAME.png
        - smoothed_value_AGENTNAME.png
        """
        try:
            import numpy as np
            import matplotlib.pyplot as plt
            from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (needed for 3D projection)

            exp_dir = self.plots_dir / "experience_bank"
            exp_dir.mkdir(parents=True, exist_ok=True)

            if not isinstance(self.results, list):
                print("Warning: results is not a list; skipping experience bank plots.")
                return

            any_plotted = False

            for run in self.results:
                agents_container = getattr(run, "agents", None)
                if agents_container is None:
                    continue

                agents_dict = getattr(agents_container, "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    agent_name = getattr(agent, "name", f"Agent_{id(agent)}")

                    exp_bank = getattr(agent, "experience_bank", None)
                    if exp_bank is None:
                        continue

                    # Unpack experience bank -> three grids
                    try:
                        num_exp_grid, value_grid, smoothed_value_grid = exp_bank
                    except Exception as e:
                        print(f"Warning: experience_bank for {agent_name} could not be unpacked: {e}")
                        continue

                    grids = [
                        ("number_of_experiences", num_exp_grid),
                        ("value", value_grid),
                        ("smoothed_value", smoothed_value_grid),
                    ]

                    for prefix, grid in grids:
                        try:
                            Z = np.asarray(grid)
                            if Z.ndim != 2:
                                print(f"Warning: {prefix} grid for {agent_name} is not 2D (ndim={Z.ndim}); skipping.")
                                continue

                            nr, nc = Z.shape

                            # SWAPPED SCALED AXES
                            x_vals = np.linspace(0, 2, nc)      # Strategy along X (columns)
                            y_vals = np.linspace(0, 100, nr)    # Wind speed (%) along Y (rows)
                            X, Y = np.meshgrid(x_vals, y_vals)

                            fig = plt.figure(figsize=(12, 8))
                            ax = fig.add_subplot(111, projection="3d")

                            surf = ax.plot_surface(
                                X, Y, Z,
                                cmap="viridis",
                                linewidth=0,
                                antialiased=True
                            )
                            fig.colorbar(surf, ax=ax, shrink=0.6, pad=0.1)

                            ax.set_title(f"{prefix.replace('_',' ').title()} — {agent_name}")
                            ax.set_xlabel("Strategy")
                            ax.set_ylabel("Wind speed (%)")
                            ax.set_zlabel(prefix.replace("_", " ").title())

                            ax.set_xlim(0, 2)
                            ax.set_ylim(0, 100)

                            plot_file = exp_dir / f"{prefix}_{agent_name}.png"
                            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                            plt.close(fig)

                            any_plotted = True
                            print(f"Experience bank surface saved to {plot_file}")

                        except Exception as e:
                            print(f"Error plotting {prefix} for {agent_name}: {e}")

            if not any_plotted:
                print("Warning: No experience_bank surfaces were generated (no agents found with experience_bank).")

        except ImportError as e:
            print(f"Warning: Matplotlib 3D plotting not available ({e}); skipping experience bank plots.")
        except Exception as e:
            print(f"Error generating experience bank surface plots: {e}")

    def _plot_experience_bank_surfaces_interactive(self):
        """
        Saves interactive (rotatable/zoomable) 3D surface plots as HTML via Plotly.
        Produces one HTML per grid per agent, in plots/experience_bank_interactive/.
        """
        try:
            import numpy as np
            import plotly.graph_objects as go
            import plotly.io as pio

            exp_dir = self.plots_dir / "experience_bank_interactive"
            exp_dir.mkdir(parents=True, exist_ok=True)

            if not isinstance(self.results, list):
                print("Warning: results is not a list; skipping interactive experience bank plots.")
                return

            any_plotted = False

            for run in self.results:
                agents_container = getattr(run, "agents", None)
                if agents_container is None:
                    continue

                agents_dict = getattr(agents_container, "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    agent_name = getattr(agent, "name", f"Agent_{id(agent)}")

                    exp_bank = getattr(agent, "experience_bank", None)
                    if exp_bank is None:
                        continue

                    try:
                        num_exp_grid, value_grid, smoothed_value_grid = exp_bank
                    except Exception as e:
                        print(f"Warning: experience_bank for {agent_name} could not be unpacked: {e}")
                        continue

                    grids = [
                        ("number_of_experiences", num_exp_grid),
                        ("value", value_grid),
                        ("smoothed_value", smoothed_value_grid),
                    ]

                    for prefix, grid in grids:
                        Z = np.asarray(grid)
                        if Z.ndim != 2:
                            print(f"Warning: {prefix} grid for {agent_name} is not 2D (ndim={Z.ndim}); skipping.")
                            continue

                        nr, nc = Z.shape

                        # SWAPPED SCALED AXES
                        x_vals = np.linspace(0, 2, nc)      # Strategy
                        y_vals = np.linspace(0, 100, nr)    # Wind speed (%)

                        fig = go.Figure(data=[go.Surface(z=Z, x=x_vals, y=y_vals, colorscale="Viridis")])

                        fig.update_layout(
                            title=f"{prefix.replace('_',' ').title()} — {agent_name}",
                            scene=dict(
                                xaxis=dict(title="Strategy", range=[0, 2]),
                                yaxis=dict(title="Wind speed (%)", range=[0, 100]),
                                zaxis=dict(title=prefix.replace("_", " ").title()),
                            ),
                            margin=dict(l=0, r=0, t=40, b=0),
                        )

                        out_file = exp_dir / f"{prefix}_{agent_name}.html"
                        pio.write_html(fig, file=str(out_file), auto_open=False, include_plotlyjs="cdn")

                        any_plotted = True
                        print(f"Interactive surface saved to {out_file}")

            if not any_plotted:
                print("Warning: No interactive experience_bank surfaces were generated.")

        except ImportError as e:
            print(f"Warning: Plotly not installed/available ({e}); skipping interactive plots.")
        except Exception as e:
            print(f"Error generating interactive experience bank plots: {e}")

    def _plot_rl_reward_learning_curve(self, ax=None):
        """Daily reward over time for RL agents, plus fixed-strategy agents as baselines.

        Raw rewards shown faintly; 50-day rolling mean shown bold.
        Fixed-strategy agents appear as dashed horizontal baselines (their mean daily revenue).
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import numpy as np

            own_fig = ax is None
            small = not own_fig

            if not isinstance(self.results, list):
                return

            if own_fig:
                fig, ax = plt.subplots(figsize=(13, 6))
            plotted = False
            tab10 = plt.cm.tab10.colors
            ci = 0

            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    name = getattr(agent, "name", f"Agent_{id(agent)}")
                    color = tab10[ci % 10]
                    ci += 1

                    # RL agent: plot learning curve
                    history = getattr(agent, "training_history", None)
                    if history and history.get("daily"):
                        df = pd.DataFrame(history["daily"])
                        if "reward" in df.columns:
                            rewards = df["reward"].astype(float).values
                            rolling = pd.Series(rewards).rolling(window=50, min_periods=1).mean()
                            ax.plot(rewards, alpha=0.15, linewidth=0.8, color=color)
                            ax.plot(rolling, linewidth=2.0, color=color, label=f"{name} (RL)")
                            plotted = True
                        continue

                    # Fixed-strategy agent: compute mean daily revenue as a baseline
                    da_rev = getattr(agent, "DA_revenue", {})
                    bal_rev = getattr(agent, "balancing_revenue", {})
                    if da_rev:
                        daily_totals = [
                            float(np.sum(da_rev.get(d, 0)) + np.sum(bal_rev.get(d, 0)))
                            for d in sorted(da_rev)
                        ]
                        if daily_totals:
                            mean_rev = float(np.mean(daily_totals))
                            ax.axhline(mean_rev, color=color, linewidth=1.5,
                                       linestyle="--", alpha=0.7,
                                       label=f"{name} (fixed, mean={mean_rev:,.0f} NOK)")
                            plotted = True

            if not plotted:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: No RL reward history found.")
                    plt.close(fig)
                return

            ax.set_title("Daily Revenue — RL Learning Curve vs Fixed Baselines",
                         fontsize=10 if small else None)
            ax.set_xlabel("Day", fontsize=8 if small else None)
            ax.set_ylabel("Daily Revenue (NOK)", fontsize=8 if small else None)
            ax.legend(fontsize=7 if small else 9)
            ax.tick_params(labelsize=8 if small else 10)
            ax.grid(True, alpha=0.3)

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "rl_reward_learning_curve.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"RL reward learning curve saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating RL reward learning curve: {e}")
            traceback.print_exc()

    def _plot_rl_benchmark_curve(self):
        """Deterministic benchmark-day revenue across PPO updates.

        Each RL agent is re-evaluated on a small set of frozen wind days after
        every PPO update. The greedy (argmax) policy gives the headline solid
        line; the sampled mean ± 1σ band shows the stochastic policy spread.
        Reference dashed line is revenue from a multiplier=1.0 (price-taker)
        policy on the same day — beating this line means the policy has
        learned something useful.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            import numpy as np

            if not isinstance(self.results, list):
                return

            # Gather all benchmark records across runs.
            all_records = []  # list of (agent_name, df)
            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue
                for agent in agents_dict.values():
                    history = getattr(agent, "training_history", None)
                    if not history or not history.get("benchmarks"):
                        continue
                    df = pd.DataFrame(history["benchmarks"])
                    if df.empty:
                        continue
                    name = getattr(agent, "name", f"Agent_{id(agent)}")
                    all_records.append((name, df))

            if not all_records:
                return

            # Map regime label -> color, agent name -> linestyle.
            all_labels = []
            for _, df in all_records:
                for lbl in df["day_label"].unique():
                    if lbl not in all_labels:
                        all_labels.append(lbl)
            # Sort by capacity factor so legend reads low→high
            label_cf = {}
            for _, df in all_records:
                for lbl, grp in df.groupby("day_label"):
                    label_cf[lbl] = float(grp["capacity_factor"].iloc[0])
            all_labels.sort(key=lambda l: label_cf.get(l, 0.0))

            cmap = plt.cm.viridis
            label_color = {
                lbl: cmap(0.05 + 0.9 * i / max(len(all_labels) - 1, 1))
                for i, lbl in enumerate(all_labels)
            }
            linestyles = ["solid", "dashed", "dotted", "dashdot"]
            agent_names = [name for name, _ in all_records]
            unique_agents = list(dict.fromkeys(agent_names))
            agent_linestyle = {
                name: linestyles[i % len(linestyles)] for i, name in enumerate(unique_agents)
            }

            def _draw_lines(ax, records_subset):
                for name, df in records_subset:
                    for label, grp in df.groupby("day_label"):
                        grp = grp.sort_values("training_days_completed")
                        x = grp["training_days_completed"].values
                        y = grp["greedy_revenue"].values
                        color = label_color[label]
                        ls = agent_linestyle[name]
                        ax.plot(x, y, color=color, linestyle=ls, linewidth=1.8,
                                marker="o", markersize=3.5)
                        if "sampled_revenue_mean" in grp.columns and grp["sampled_revenue_mean"].notna().any():
                            mean = grp["sampled_revenue_mean"].values
                            std = grp["sampled_revenue_std"].values
                            ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.12)
                        if "reference_revenue" in grp.columns and len(grp) > 0:
                            ref = float(grp["reference_revenue"].iloc[0])
                            ax.axhline(ref, color=color, linewidth=0.8,
                                       linestyle=":", alpha=0.55)

            def _add_split_legend(ax, agents_in_axis):
                regime_handles = [
                    Line2D([], [], color=label_color[lbl], linewidth=2.0,
                           label=f"{lbl} (cf={label_cf[lbl]:.2f})")
                    for lbl in all_labels
                ]
                agent_handles = [
                    Line2D([], [], color="black", linestyle=agent_linestyle[name],
                           linewidth=2.0, label=name)
                    for name in agents_in_axis
                ]
                ref_handle = Line2D([], [], color="gray", linestyle=":", linewidth=1.0,
                                    label="multiplier=1.0 reference")
                first = ax.legend(handles=regime_handles, loc="upper left",
                                  fontsize=7, title="wind regime", title_fontsize=8)
                ax.add_artist(first)
                ax.legend(handles=agent_handles + [ref_handle], loc="lower right",
                          fontsize=7, title="agent", title_fontsize=8)

            # Main combined plot
            fig, ax = plt.subplots(figsize=(13, 6))
            _draw_lines(ax, all_records)
            ax.set_title(
                "Benchmark-day revenue across PPO updates "
                "(frozen environment, full re-clear; solid = greedy, band = sampled ±1σ)"
            )
            ax.set_xlabel("Training days completed")
            ax.set_ylabel("Daily revenue (NOK)")
            ax.grid(True, alpha=0.3)
            _add_split_legend(ax, unique_agents)
            fig.tight_layout()
            plot_file = self.plots_dir / "rl_benchmark_curve.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"RL benchmark curve saved to {plot_file}")

            # Per-agent subplots when there is more than one RL agent
            if len(unique_agents) > 1:
                for name in unique_agents:
                    subset = [(n, df) for n, df in all_records if n == name]
                    fig, ax = plt.subplots(figsize=(11, 5.5))
                    _draw_lines(ax, subset)
                    ax.set_title(f"Benchmark-day revenue — {name}")
                    ax.set_xlabel("Training days completed")
                    ax.set_ylabel("Daily revenue (NOK)")
                    ax.grid(True, alpha=0.3)
                    _add_split_legend(ax, [name])
                    fig.tight_layout()
                    safe = name.replace(" ", "_").replace("/", "_")
                    pf = self.plots_dir / f"rl_benchmark_curve_{safe}.png"
                    fig.savefig(pf, dpi=300, bbox_inches="tight")
                    plt.close(fig)
                    print(f"RL benchmark curve ({name}) saved to {pf}")

        except Exception as e:
            import traceback
            print(f"Error generating RL benchmark curve: {e}")
            traceback.print_exc()

    def _plot_rl_update_metrics(self):
        """Four-panel PPO health dashboard per update step.

        - Explained variance: how well the critic predicts returns (0→random, 1→perfect).
        - Clip fraction: fraction of ratios outside [1-ε, 1+ε]. Healthy range ≈ 5–30%.
        - Approx KL: mean log-ratio between old and new policy. Healthy ≈ 0.005–0.02.
        - Entropy: should start high (exploration) and gently decay.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt

            if not isinstance(self.results, list):
                return

            fig, axes = plt.subplots(4, 1, figsize=(12, 14), sharex=True)
            plotted = False

            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    history = getattr(agent, "training_history", None)
                    if not history or not history.get("updates"):
                        continue

                    df = pd.DataFrame(history["updates"])
                    name = getattr(agent, "name", f"Agent_{id(agent)}")

                    for col, ax in [
                        ("explained_variance", axes[0]),
                        ("clip_fraction",      axes[1]),
                        ("approx_kl",          axes[2]),
                        ("entropy",            axes[3]),
                    ]:
                        if col in df.columns:
                            ax.plot(df[col], linewidth=1.5, label=name)

                    plotted = True

            if not plotted:
                print("Warning: No RL update history found.")
                plt.close(fig)
                return

            # Reference lines / shading for healthy ranges
            axes[0].axhline(1.0,  color="green",  linewidth=1, linestyle="--", alpha=0.5)
            axes[0].axhline(0.0,  color="red",    linewidth=1, linestyle="--", alpha=0.5)
            axes[1].axhspan(0.05, 0.30, color="green", alpha=0.07)  # healthy clip range
            axes[2].axhspan(0.005, 0.02, color="green", alpha=0.07) # healthy KL range

            axes[0].set_title("Explained Variance (0 = random critic, 1 = perfect)")
            axes[1].set_title("Clip Fraction (healthy: 5–30 %)")
            axes[2].set_title("Approx KL Divergence (healthy: 0.005–0.02)")
            axes[3].set_title("Entropy (should start high, decay gradually)")

            for ax in axes:
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

            axes[-1].set_xlabel("PPO Update Index")
            fig.tight_layout()

            plot_file = self.plots_dir / "rl_update_metrics.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"RL update metrics saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating RL update metrics plot: {e}")
            traceback.print_exc()

    def _plot_rl_action_drift(self, ax=None):
        """Mean bid multiplier over time.

        RL agents: faint daily-mean line + bold 50-day rolling mean.
        Fixed wind agents: dashed horizontal at strategy_number for direct
        comparison against the RL agent's drifting policy.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D

            own_fig = ax is None
            small = not own_fig

            if not isinstance(self.results, list):
                print("Warning: results is not a list; skipping RL action drift plot.")
                return

            if own_fig:
                fig, ax = plt.subplots(figsize=(13, 6))
            plotted = False

            tab10 = plt.cm.tab10.colors
            ci = 0
            legend_handles = []
            observed_max = 1.0

            # Plot x-extent (simulated days), taken from any RL daily history, so
            # scheduled fixed agents can be drawn as step lines over the full range.
            n_days_plot = 0
            for run in self.results:
                ac = getattr(run, "agents", None)
                ad = getattr(ac, "agents", None) if ac is not None else None
                if not isinstance(ad, dict):
                    continue
                for agent in ad.values():
                    h = getattr(agent, "training_history", None)
                    if h and h.get("daily"):
                        n_days_plot = max(n_days_plot, len(h["daily"]))

            for run in self.results:
                agents_container = getattr(run, "agents", None)
                if agents_container is None:
                    continue

                agents_dict = getattr(agents_container, "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    if getattr(agent, "config", {}).get("bidding_curve") != "wind":
                        continue

                    agent_name = getattr(agent, "name", f"Agent_{id(agent)}")
                    color = tab10[ci % 10]
                    ci += 1

                    history = getattr(agent, "training_history", None)
                    has_daily = (history and "daily" in history
                                 and len(history.get("daily", [])) > 0)

                    if has_daily:
                        df = pd.DataFrame(history["daily"])
                        if "mean_multiplier" not in df.columns:
                            continue
                        daily = df["mean_multiplier"].astype(float).values
                        rolling = (pd.Series(daily)
                                   .rolling(window=50, min_periods=1).mean().values)
                        ax.plot(daily, color=color, linewidth=0.7, alpha=0.15)
                        bold_line, = ax.plot(rolling, color=color, linewidth=2.2,
                                             label=f"{agent_name} (RL)")
                        legend_handles.append(bold_line)
                        observed_max = max(observed_max, float(np.nanmax(rolling)),
                                           float(np.nanmax(daily)))
                        plotted = True
                        continue

                    # Fixed wind agent: a dashed step line following
                    # strategy_schedule if present, else a flat line at
                    # strategy_number.
                    cfg = getattr(agent, "config", {})
                    schedule = cfg.get("strategy_schedule")
                    if schedule and n_days_plot > 0:
                        xs, ys = [], []
                        for i, (day, mult) in enumerate(schedule):
                            start = max(0, int(day))
                            end = (int(schedule[i + 1][0])
                                   if i + 1 < len(schedule) else n_days_plot)
                            xs.extend([start, end])
                            ys.extend([float(mult), float(mult)])
                        ax.plot(xs, ys, color=color, linewidth=1.8,
                                linestyle="--", alpha=0.85)
                        legend_handles.append(Line2D(
                            [], [], color=color, linewidth=1.8, linestyle="--",
                            label=f"{agent_name} (fixed, scheduled)",
                        ))
                        observed_max = max(observed_max,
                                           max(float(m) for _, m in schedule))
                        plotted = True
                        continue

                    strat = cfg.get("strategy_number")
                    if strat is None:
                        continue
                    strat = float(strat)
                    ax.axhline(strat, color=color, linewidth=1.8,
                               linestyle="--", alpha=0.85)
                    legend_handles.append(Line2D(
                        [], [], color=color, linewidth=1.8, linestyle="--",
                        label=f"{agent_name} (fixed {strat:g}×)",
                    ))
                    observed_max = max(observed_max, strat)
                    plotted = True

            if not plotted:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: No RL action history found.")
                    plt.close(fig)
                return

            ax.set_ylim(0, max(2.0, observed_max + 0.1))
            ax.set_title("Mean Bid Multiplier Over Time\n(faint = daily, bold = 50-day rolling)",
                         fontsize=_REPORT_FONTS["title"])
            ax.set_xlabel("Day", fontsize=_REPORT_FONTS["label"])
            ax.set_ylabel("Mean Multiplier", fontsize=_REPORT_FONTS["label"])
            ax.tick_params(labelsize=_REPORT_FONTS["tick"])
            ax.grid(True, alpha=0.3)
            ax.legend(handles=legend_handles,
                      fontsize=_REPORT_FONTS["legend"],
                      loc="best")

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "rl_action_drift.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"RL action drift plot saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating RL action drift plot: {e}")
            traceback.print_exc()

    def _plot_rl_action_distribution(self):
        """Stacked area chart showing how the distribution over bid-multiplier actions
        evolves over time for each RL agent.

        Each band corresponds to one action index (= one bid multiplier).  A converging
        policy should see one or two bands dominate; a stuck-at-uniform policy means the
        bands stay equal — a sign of insufficient learning.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import numpy as np

            if not isinstance(self.results, list):
                return

            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    if not getattr(agent, "learning", False):
                        continue

                    strategy_logs = getattr(agent, "strategy_logs", {})
                    multipliers = getattr(agent, "action_multipliers", None)
                    name = getattr(agent, "name", f"Agent_{id(agent)}")

                    if not strategy_logs or multipliers is None:
                        continue

                    n_actions = len(multipliers)
                    days = sorted(strategy_logs.keys())
                    dist_matrix = []

                    for day in days:
                        raw = strategy_logs[day]
                        # For RL agents strategy_logs stores a list of int action indices (shape 96)
                        if not raw or not isinstance(raw[0], (int, np.integer)):
                            continue
                        counts = np.bincount(raw, minlength=n_actions)[:n_actions]
                        dist_matrix.append(counts / counts.sum())

                    if not dist_matrix:
                        continue

                    dist_matrix = np.array(dist_matrix)  # shape (n_days, n_actions)
                    window = 50
                    smoothed = np.array([
                        pd.DataFrame(dist_matrix).rolling(window, min_periods=1).mean().values
                    ])[0]

                    fig, ax = plt.subplots(figsize=(13, 5))
                    x = np.arange(len(days))
                    colors = plt.cm.viridis(np.linspace(0.1, 0.9, n_actions))
                    bottom = np.zeros(len(days))

                    for i in range(n_actions):
                        ax.fill_between(x, bottom, bottom + smoothed[:, i],
                                        color=colors[i], alpha=0.85,
                                        label=f"×{multipliers[i]:.2f}")
                        bottom += smoothed[:, i]

                    ax.set_title(f"Action Distribution Over Time — {name} (50-day rolling)")
                    ax.set_xlabel("Day")
                    ax.set_ylabel("Fraction of time slots")
                    ax.set_ylim(0, 1)
                    ax.legend(title="Bid multiplier", loc="upper left",
                              bbox_to_anchor=(1.01, 1), fontsize=8)
                    ax.grid(True, alpha=0.2)
                    fig.tight_layout()

                    safe_name = name.replace(" ", "_")
                    plot_file = self.plots_dir / f"rl_action_distribution_{safe_name}.png"
                    fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                    plt.close(fig)
                    print(f"RL action distribution saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating RL action distribution plot: {e}")
            traceback.print_exc()

    def _plot_rl_action_concentration(self, ax=None):
        """Daily share of the single most-played action across the 96 slots.

        Uniform policy over 21 actions -> ~1/21 = 0.048.
        Fully collapsed policy -> 1.0.
        Distinguishes "hard collapse on one action" from "near-uniform / no
        learning" when the mean-multiplier line is flat at 1.0 either way.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import numpy as np

            if not isinstance(self.results, list):
                return

            own_fig = ax is None
            if own_fig:
                fig, ax = plt.subplots(figsize=(13, 5))

            tab10 = plt.cm.tab10.colors
            ci = 0
            plotted = False
            n_actions_seen = None

            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue

                for agent in agents_dict.values():
                    if not getattr(agent, "learning", False):
                        continue

                    strategy_logs = getattr(agent, "strategy_logs", {})
                    multipliers = getattr(agent, "action_multipliers", None)
                    name = getattr(agent, "name", f"Agent_{id(agent)}")

                    if not strategy_logs or multipliers is None:
                        continue

                    n_actions = len(multipliers)
                    n_actions_seen = n_actions
                    days = sorted(strategy_logs.keys())
                    concentration = []

                    for day in days:
                        raw = strategy_logs[day]
                        if not raw or not isinstance(raw[0], (int, np.integer)):
                            concentration.append(np.nan)
                            continue
                        counts = np.bincount(raw, minlength=n_actions)[:n_actions]
                        concentration.append(counts.max() / counts.sum())

                    arr = np.array(concentration, dtype=float)
                    rolling = pd.Series(arr).rolling(window=50, min_periods=1).mean().values

                    color = tab10[ci % 10]
                    ci += 1
                    ax.plot(arr, color=color, linewidth=0.7, alpha=0.2)
                    ax.plot(rolling, color=color, linewidth=2.0, label=name)
                    plotted = True

            if not plotted:
                if own_fig:
                    print("Warning: No RL action history found for concentration plot.")
                    plt.close(fig)
                return

            if n_actions_seen:
                uniform = 1.0 / n_actions_seen
                ax.axhline(uniform, color="black", linestyle=":", linewidth=1,
                           alpha=0.6, label=f"uniform ({uniform:.3f})")

            ax.set_ylim(0, 1)
            ax.set_title("Action Concentration Over Time\n"
                         "(share of most-played action across 96 slots; 50-day rolling)")
            ax.set_xlabel("Day")
            ax.set_ylabel("Max-action share")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", fontsize=9)

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "rl_action_concentration.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"RL action concentration saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating RL action concentration plot: {e}")
            traceback.print_exc()

    def _plot_balancing_price_premium(self, ax=None):
        """Daily balancing-price premium over the DA spot price.

        Premium = mean(balancing_price[day]) - mean(spot_price[day]).
        Positive (green): balancing was more expensive than DA — undercommitting pays.
        Negative (red):   balancing was cheaper than DA — overcommitting would have been fine.
        A 30-day rolling mean is overlaid as a black line to show the trend.

        In own-figure mode an asymmetry sub-panel is added on the right showing the
        mean positive and mean negative premium magnitudes, with share-of-days
        annotations so chronic skew is visible at a glance.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import numpy as np

            own_fig = ax is None

            if not isinstance(self.results, list):
                return

            run = self.results[0]
            spot_dict = getattr(run, "spot_prices", {})
            bal_dict  = getattr(run, "balancing_prices", {})

            days = sorted(set(spot_dict) & set(bal_dict))
            if not days:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: no overlapping spot/balancing days; skipping premium plot.")
                return

            premiums = np.array([
                float(np.mean(bal_dict[d])) - float(np.mean(spot_dict[d]))
                for d in days
            ])

            x = np.arange(len(days))
            colors = np.where(premiums >= 0, "seagreen", "crimson")
            rolling = pd.Series(premiums).rolling(window=50, min_periods=1).mean().values

            if own_fig:
                fig, ax = plt.subplots(figsize=(13, 6))

            ax.bar(x, premiums, color=colors, alpha=0.6, width=1.0)
            ax.plot(x, rolling, color="black", linewidth=2.2, label="50-day rolling mean")
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)

            ax.set_title("Balancing Price Premium\n(green = bal > DA; red = bal < DA)",
                         fontsize=_REPORT_FONTS["title"])
            ax.set_xlabel("Day", fontsize=_REPORT_FONTS["label"])
            ax.set_ylabel("Premium (NOK/MWh)", fontsize=_REPORT_FONTS["label"])
            ax.legend(fontsize=_REPORT_FONTS["legend"], loc="upper left")
            ax.tick_params(labelsize=_REPORT_FONTS["tick"])
            ax.grid(True, alpha=0.25, axis="y")

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "balancing_price_premium.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Balancing price premium plot saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating balancing price premium plot: {e}")
            traceback.print_exc()

    def _plot_agent_profit_bars(self, ax=None):
        """Horizontal bar chart of total profit (DA + balancing) per wind agent.

        One bar per producer (hydro/consumer excluded). Bars are sorted by
        total revenue. RL agents are coloured blue, fixed agents grey. Each
        bar is annotated with total NOK at the tip and NOK per installed MW
        inside the bar so small and large agents are comparable.
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np

            own_fig = ax is None
            small = not own_fig

            if not isinstance(self.results, list):
                return

            rows = []
            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue
                for agent_key, agent in agents_dict.items():
                    if getattr(agent, "agent_type", "producer") != "producer":
                        continue
                    if getattr(agent, "config", {}).get("bidding_curve") == "hydro":
                        continue
                    da_rev = getattr(agent, "DA_revenue", {})
                    bal_rev = getattr(agent, "balancing_revenue", {})
                    if not da_rev:
                        continue
                    total = float(sum(
                        np.sum(da_rev.get(d, 0)) + np.sum(bal_rev.get(d, 0))
                        for d in da_rev.keys()
                    ))
                    cap = float(getattr(agent, "installed_capacity", 0) or 0)
                    per_mw = total / cap if cap > 0 else float("nan")
                    is_rl = bool(getattr(agent, "learning", False))
                    rows.append({
                        "name": getattr(agent, "name", agent_key),
                        "total": total,
                        "per_mw": per_mw,
                        "is_rl": is_rl,
                    })

            if not rows:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
                    ax.set_axis_off()
                else:
                    print("Warning: No revenue data found for agent profit bars.")
                return

            rows.sort(key=lambda r: r["total"])  # ascending → biggest at top after y-flip
            names = [r["name"] for r in rows]
            totals = np.array([r["total"] for r in rows])
            per_mws = [r["per_mw"] for r in rows]
            colors = ["#4c78a8" if r["is_rl"] else "#9aa0a6" for r in rows]

            if own_fig:
                fig, ax = plt.subplots(figsize=(12, max(3.5, 0.7 * len(rows) + 2.5)))

            y = np.arange(len(rows))
            bars = ax.barh(y, totals, color=colors, alpha=0.9, edgecolor="white")
            ax.axvline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)

            ax.set_yticks(y)
            ax.set_yticklabels(names, fontsize=_REPORT_FONTS["label"])
            ax.set_xlabel("Total revenue (NOK)", fontsize=_REPORT_FONTS["label"])
            ax.set_title("Total Agent Profit (DA + Balancing)",
                         fontsize=_REPORT_FONTS["title"])
            ax.tick_params(labelsize=_REPORT_FONTS["tick"])
            ax.grid(True, alpha=0.25, axis="x")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            # Pretty-format NOK at sensible scale
            max_abs = float(np.max(np.abs(totals))) if len(totals) else 0.0
            if max_abs >= 1e6:
                def _fmt_total(v):
                    return f"{v / 1e6:.2f} M NOK"
            elif max_abs >= 1e3:
                def _fmt_total(v):
                    return f"{v / 1e3:.0f} k NOK"
            else:
                def _fmt_total(v):
                    return f"{v:.0f} NOK"

            # Headroom on the positive (and negative) side for the bar-tip labels.
            xmin, xmax = ax.get_xlim()
            pad = (xmax - xmin) * 0.18
            ax.set_xlim(xmin - pad, xmax + pad)
            for i, (bar, r) in enumerate(zip(bars, rows)):
                total = r["total"]
                per_mw = r["per_mw"]
                # Tip label (outside the bar end).
                if total >= 0:
                    ax.text(total, i, "  " + _fmt_total(total),
                            ha="left", va="center",
                            fontsize=_REPORT_FONTS["annot"],
                            fontweight="bold")
                else:
                    ax.text(total, i, _fmt_total(total) + "  ",
                            ha="right", va="center",
                            fontsize=_REPORT_FONTS["annot"],
                            fontweight="bold")
                # Inside-bar label with NOK/MW.
                if np.isfinite(per_mw) and abs(total) > 0:
                    if per_mw >= 1e3 or per_mw <= -1e3:
                        inside = f"{per_mw / 1e3:.1f}k NOK/MW"
                    else:
                        inside = f"{per_mw:.0f} NOK/MW"
                    x_in = total * 0.02 if total >= 0 else total * 0.02
                    ha = "left" if total >= 0 else "right"
                    ax.text(x_in, i, inside,
                            ha=ha, va="center",
                            fontsize=_REPORT_FONTS["annot"] - 1,
                            color="white")

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "agent_profit_totals.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Agent profit totals saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating agent profit bars: {e}")
            traceback.print_exc()

    def _plot_agent_daily_profit(self, ax=None):
        """Detrended cumulative profit per wind agent.

        Cumulative per-MW profit with the shared mean daily rate subtracted,
        so lines stay near zero and relative differences are clearly visible.
        Each line is annotated with its total profit at the endpoint.
        """
        try:
            import matplotlib.pyplot as plt
            import numpy as np

            own_fig = ax is None

            if not isinstance(self.results, list):
                return

            series = []
            for run in self.results:
                agents_dict = getattr(getattr(run, "agents", None), "agents", None)
                if not isinstance(agents_dict, dict):
                    continue
                for agent_key, agent in agents_dict.items():
                    if getattr(agent, "agent_type", "producer") != "producer":
                        continue
                    if getattr(agent, "config", {}).get("bidding_curve") == "hydro":
                        continue
                    da_rev = getattr(agent, "DA_revenue", {})
                    bal_rev = getattr(agent, "balancing_revenue", {})
                    if not da_rev:
                        continue
                    days_sorted = sorted(da_rev.keys())
                    daily = np.array([
                        float(np.sum(da_rev.get(d, 0)) + np.sum(bal_rev.get(d, 0)))
                        for d in days_sorted
                    ])
                    cap = float(getattr(agent, "installed_capacity", 0) or 1)
                    daily_per_mw = daily / cap
                    total = float(np.sum(daily))
                    is_rl = bool(getattr(agent, "learning", False))
                    series.append({
                        "name": getattr(agent, "name", agent_key),
                        "daily_per_mw": daily_per_mw,
                        "total": total,
                        "is_rl": is_rl,
                    })

            if not series:
                if not own_fig:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes)
                    ax.set_axis_off()
                return

            if own_fig:
                fig, ax = plt.subplots(figsize=(12, 5))

            # Distinct colorblind-friendly palette assigned per agent (in order),
            # so every line is clearly distinguishable. Linestyle separates RL
            # (solid) from fixed (dashed).
            palette = ["#4c78a8", "#f58518", "#54a24b", "#e45756",
                       "#b279a2", "#9d755d", "#17becf", "#bcbd22"]
            color_idx = 0

            all_daily = np.stack([s["daily_per_mw"] for s in series], axis=0)
            shared_mean = np.mean(all_daily)

            for s in series:
                detrended = np.cumsum(s["daily_per_mw"] - shared_mean)
                x = np.arange(len(detrended))

                color = palette[color_idx % len(palette)]
                color_idx += 1
                if s["is_rl"]:
                    ls, lw, alpha = "-", 1.8, 0.95
                else:
                    ls, lw, alpha = "--", 1.5, 0.9

                ax.plot(x, detrended, label=s["name"], color=color,
                        linewidth=lw, linestyle=ls, alpha=alpha)

                total = s["total"]
                if total >= 1e6:
                    lbl = f"{total / 1e6:.1f}M"
                elif total >= 1e3:
                    lbl = f"{total / 1e3:.0f}k"
                else:
                    lbl = f"{total:.0f}"
                ax.annotate(lbl, xy=(x[-1], detrended[-1]),
                            xytext=(5, 0), textcoords="offset points",
                            fontsize=_REPORT_FONTS["annot"] - 1,
                            color=color, fontweight="bold", va="center")

            ax.axhline(0, color="black", linewidth=0.6, linestyle="--", alpha=0.3)
            ax.set_xlabel("Day", fontsize=_REPORT_FONTS["label"])
            ax.set_ylabel("Cumulative NOK/MW (detrended)", fontsize=_REPORT_FONTS["label"])
            ax.set_title("Detrended Cumulative Profit (per MW, shared baseline)",
                         fontsize=_REPORT_FONTS["title"])
            ax.tick_params(labelsize=_REPORT_FONTS["tick"])
            ax.legend(fontsize=_REPORT_FONTS["legend"], loc="best")
            ax.grid(True, alpha=0.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            if own_fig:
                fig.tight_layout()
                plot_file = self.plots_dir / "agent_daily_profit.png"
                fig.savefig(plot_file, dpi=300, bbox_inches="tight")
                plt.close(fig)
                print(f"Agent daily profit saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating agent daily profit: {e}")
            traceback.print_exc()

    def _plot_wind_forecast_error(self):
        """Wind forecast error (forecast − actual) over the simulation timeline.

        Aggregates across all wind zones at 15-min resolution. A 7-day rolling
        mean is overlaid to expose systematic skew, and a stats box summarizes
        bias, MAE, RMSE, and % bias relative to mean realized production.
        """
        try:
            import pandas as pd
            import matplotlib.pyplot as plt
            import numpy as np

            if not isinstance(self.results, list):
                return
            run = self.results[0]
            data = getattr(run, "data", None)
            if data is None or not hasattr(data, "wind_data"):
                print("Warning: run has no wind_data; skipping forecast error plot.")
                return

            wind = data.wind_data
            zones = list(wind.get("actual", {}).keys())
            if not zones:
                print("Warning: no wind zones; skipping forecast error plot.")
                return

            actual_days = set.intersection(*(set(wind["actual"][z].keys()) for z in zones))
            forecast_days = set.intersection(*(set(wind["forecast"][z].keys()) for z in zones))
            days = sorted(actual_days & forecast_days)
            if not days:
                print("Warning: no overlapping wind days; skipping forecast error plot.")
                return

            actual_chunks, forecast_chunks = [], []
            for d in days:
                a = sum(np.asarray(wind["actual"][z][d], dtype=float) for z in zones)
                f = sum(np.asarray(wind["forecast"][z][d]["avg"], dtype=float) for z in zones)
                actual_chunks.append(a)
                forecast_chunks.append(f)
            actual = np.concatenate(actual_chunks)
            forecast = np.concatenate(forecast_chunks)
            error = forecast - actual  # +ve = over-forecast

            start = pd.to_datetime(days[0])
            idx = pd.date_range(start=start, periods=len(error), freq="15min")

            window_days = max(7, len(days) // 10)
            window = window_days * 96
            rolling = pd.Series(error, index=idx).rolling(window=window, min_periods=1).mean()

            mean_bias = float(np.mean(error))
            mae = float(np.mean(np.abs(error)))
            rmse = float(np.sqrt(np.mean(error ** 2)))
            mean_actual = float(np.mean(actual))
            pct_bias = (mean_bias / mean_actual * 100.0) if mean_actual > 0 else float("nan")
            total_capacity = float(sum(wind.get("zone_capacity", {}).get(z, 0.0) for z in zones))

            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(idx, error, color="lightgray", linewidth=0.6, alpha=0.7,
                    label="15-min error")
            ax.plot(rolling.index, rolling.values, color="black", linewidth=2.0,
                    label=f"{window_days}-day rolling mean")
            ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)

            ax.fill_between(rolling.index, rolling.values, 0,
                            where=(rolling.values >= 0), color="crimson", alpha=0.15,
                            interpolate=True, label="over-forecast region")
            ax.fill_between(rolling.index, rolling.values, 0,
                            where=(rolling.values < 0), color="seagreen", alpha=0.15,
                            interpolate=True, label="under-forecast region")

            stats_txt = (
                f"Zones: {', '.join(zones)}\n"
                f"Total capacity: {total_capacity:.0f} MW\n"
                f"Mean bias (forecast − actual): {mean_bias:+.2f} MW\n"
                f"% bias vs mean actual:         {pct_bias:+.2f} %\n"
                f"MAE:  {mae:.2f} MW\n"
                f"RMSE: {rmse:.2f} MW"
            )
            ax.text(0.99, 0.97, stats_txt, transform=ax.transAxes,
                    ha="right", va="top", family="monospace", fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                              edgecolor="gray", alpha=0.85))

            ax.set_title("Wind Forecast Error over Simulation Period\n"
                         "(positive = forecast over-predicted; negative = forecast under-predicted)")
            ax.set_xlabel("Date")
            ax.set_ylabel("Forecast − Actual (MW)")
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(True, alpha=0.25, axis="y")
            fig.autofmt_xdate()
            fig.tight_layout()

            plot_file = self.plots_dir / "wind_forecast_error.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Wind forecast error plot saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating wind forecast error plot: {e}")
            traceback.print_exc()

    def _build_case_description(self) -> str:
        """Multi-line case summary auto-generated from self.config."""
        cfg = self.config or {}
        name = cfg.get("sim_specs", {}).get("name", "unnamed")
        time = cfg.get("data", {}).get("time", {})
        start = time.get("start_day", "?")
        end = time.get("end_day", "?")

        ext = cfg.get("data", {}).get("data_extension", {})
        n_sim_days = ext.get("number_of_days") if ext.get("do_data_extension") else None
        extension_str = f"  ·  {n_sim_days} sim days" if n_sim_days else ""

        agents = cfg.get("agents", {})
        by_strategy = {}
        for a in agents.values():
            key = a.get("strategy", "?")
            bidding = a.get("bidding_curve")
            if bidding in ("hydro", "consumer"):
                key = bidding
            by_strategy[key] = by_strategy.get(key, 0) + 1
        agent_str = ", ".join(f"{n}× {k}" for k, n in sorted(by_strategy.items()))

        bal_mode = cfg.get("environment", {}).get("balancing", {}).get(
            "settlement_mode", "single_price")
        bias = cfg.get("data", {}).get("wind", {}).get("bias_correction", {}).get("enabled", False)
        bias_str = "ENABLED" if bias else "disabled"

        return (
            f"CASE: {name}\n"
            f"period: {start} → {end}{extension_str}  ·  balancing: {bal_mode}\n"
            f"agents: {agent_str}\n"
            f"wind bias correction: {bias_str}"
        )

    def _plot_dashboard(self):
        """Report-ready 2×2 dashboard with the four headline plots.

        Top-left:    DA + balancing price histogram
        Top-right:   Daily balancing-price premium (with asymmetry inset)
        Bottom-left: Daily agent profit (rolling average)
        Bottom-right: Mean bid multiplier over time (RL drift + fixed lines)
        """
        try:
            import matplotlib.pyplot as plt
            from matplotlib.gridspec import GridSpec

            fig = plt.figure(figsize=(20, 13))
            gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.22)

            self._plot_spot_price_histogram(ax=fig.add_subplot(gs[0, 0]))
            self._plot_balancing_price_premium(ax=fig.add_subplot(gs[0, 1]))
            self._plot_agent_daily_profit(ax=fig.add_subplot(gs[1, 0]))
            self._plot_rl_action_drift(ax=fig.add_subplot(gs[1, 1]))

            plot_file = self.plots_dir / "dashboard.png"
            fig.savefig(plot_file, dpi=300, bbox_inches="tight")
            plt.close(fig)
            print(f"Dashboard saved to {plot_file}")

        except Exception as e:
            import traceback
            print(f"Error generating dashboard: {e}")
            traceback.print_exc()


