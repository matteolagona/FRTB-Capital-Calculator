from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from frtb_sbm.regulation import MEASURES, RISK_CLASSES, SCENARIOS

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, GREY = "#191919", "#666666"
CURRENCY_COLORS = {"EUR": BLUE, "USD": ORANGE, "GBP": AQUA}
MEASURE_COLORS = dict(zip(MEASURES, (BLUE, ORANGE, AQUA)))
SCENARIO_COLORS = dict(zip(SCENARIOS, ("#84b9f3", "#257de0", "#0e3d7e")))
DESK_COLORS = {"Rates": BLUE, "Credit": ORANGE, "Equity": AQUA, "FX": YELLOW, "Commodity": MAGENTA}
LOSS_STYLES = {"full": ("Full valuation", INK, "-"), "delta": ("Delta", BLUE, "--"), "delta_gamma": ("Delta and gamma", ORANGE, "-.")}


def set_style() -> None:
    plt.rcParams.update(
        {"figure.dpi": 120, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False}
    )


def plot_rate_delta(by_tenor: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(9, 4))
    width, positions = 0.27, np.arange(len(by_tenor))
    for i, currency in enumerate(by_tenor.columns):
        ax.bar(positions + (i - 1) * width, by_tenor[currency] / 1e3, 0.9 * width, color=CURRENCY_COLORS[currency], label=currency)
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(positions, [f"{tenor:g}" for tenor in by_tenor.index])
    ax.set_xlabel("Tenor (years)")
    ax.set_ylabel("Change of value for 1 bp (thousand EUR)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_bucket_charges(buckets: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(8, 4))
    positions = np.arange(len(buckets))
    ax.bar(positions - 0.2, buckets["charge"] / 1e3, 0.36, color=BLUE, label="Risk position of the bucket")
    ax.bar(positions + 0.2, buckets["net"] / 1e3, 0.36, color=ORANGE, label="Net weighted sensitivity")
    ax.axhline(0, color=INK, lw=0.7)
    ax.set_xticks(positions, buckets.index)
    ax.set_xlabel("Equity bucket")
    ax.set_ylabel("Thousand EUR")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_loss_profiles(profiles: dict[str, tuple[pd.DataFrame, float]]):
    fig, axes = plt.subplots(1, len(profiles), figsize=(11, 4.2), squeeze=False)
    for ax, (title, (profile, shock)) in zip(axes[0], profiles.items()):
        for name, (label, color, style) in LOSS_STYLES.items():
            ax.plot(profile[name] / 1e3, color=color, ls=style, lw=2, label=label)
        for side in (-shock, shock):
            ax.axvline(side, color=GREY, lw=0.9, ls=":", label="Regulatory shock" if side < 0 else None)
        ax.axhline(0, color=INK, lw=0.7)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Change of the underlying")
    axes[0, 0].set_ylabel("Loss (thousand EUR)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def plot_capital(components: pd.Series):
    table = components.unstack("measure").loc[list(RISK_CLASSES[::-1]), list(MEASURES)] / 1e6
    fig, ax = plt.subplots(figsize=(9, 3.8))
    left = np.zeros(len(table))
    for measure in MEASURES:
        ax.barh(table.index, table[measure], 0.6, left=left, color=MEASURE_COLORS[measure], edgecolor="white", lw=1.5, label=measure)
        left += table[measure].to_numpy()
    for y, total in enumerate(left):
        ax.text(total + 0.03, y, f"{total:.2f}", va="center", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 1.1 * left.max())
    ax.set_xlabel("Capital requirement (million EUR)")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def plot_scenario_differences(components: pd.DataFrame):
    shown = components[components["medium"] > 0].iloc[::-1]
    difference = shown[["low", "high"]].sub(shown["medium"], axis=0) / 1e3
    fig, ax = plt.subplots(figsize=(9, 5))
    positions = np.arange(len(difference))
    for name, offset in (("low", 0.2), ("high", -0.2)):
        ax.barh(positions + offset, difference[name], 0.36, color=SCENARIO_COLORS[name], label=f"{name.capitalize()} correlations")
    ax.axvline(0, color=INK, lw=0.7)
    ax.set_yticks(positions, [f"{risk_class}, {measure.lower()}" for risk_class, measure in difference.index])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Difference from the medium correlations (thousand EUR)")
    ax.legend(fontsize=9)
    fig.tight_layout()
    return fig


def plot_contributions(contributions: pd.Series, desks: pd.Series):
    ordered = contributions.sort_values() / 1e6
    fig, ax = plt.subplots(figsize=(9, 7.5))
    ax.barh(ordered.index, ordered, 0.7, color=[DESK_COLORS[desks[name]] for name in ordered.index])
    ax.axvline(0, color=INK, lw=0.7)
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_xlabel("Contribution to the capital requirement (million EUR)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in DESK_COLORS.values()]
    ax.legend(handles, DESK_COLORS, fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig


def plot_hedge_sweeps(sweeps: dict[str, pd.DataFrame]):
    fig, axes = plt.subplots(1, len(sweeps), figsize=(12, 4), sharey=True)
    for ax, (title, sweep) in zip(axes, sweeps.items()):
        for scenario in SCENARIOS:
            ax.plot(sweep[scenario], color=SCENARIO_COLORS[scenario], lw=2, label=f"{scenario.capitalize()} correlations")
        ax.axhline(1, color=GREY, lw=0.9, ls=":", label="Without the hedge")
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Hedge over position")
    axes[0].set_ylabel("Delta charge over weighted position")
    axes[0].set_ylim(0, None)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="lower center", fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


def plot_risk_weights(table: pd.DataFrame):
    ordered = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    styles = {
        "risk_weight": ("Risk weight", INK, "|", 16), "stressed": ("Expected shortfall, worst year", ORANGE, "o", 8),
        "full_sample": ("Expected shortfall, full sample", BLUE, "s", 7),
    }
    for name, (label, color, marker, size) in styles.items():
        ax.plot(ordered[name], ordered.index, ls="", marker=marker, ms=size, mew=2.5 if marker == "|" else 0, color=color, label=label)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0, None)
    ax.set_xlabel("Loss over the liquidity horizon")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    return fig
