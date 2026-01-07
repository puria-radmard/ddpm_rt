"""
Plotting functions for diffusion-based RT modeling (Binary 2AFC).

Includes plots for reproducing Rafiei & Rahnev (2021) Figure 3:
- d' vs RT
- RT_error - RT_correct vs SAT
- SD(RT)/mean(RT) vs SAT
- skewness(RT) vs SAT
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from typing import Optional, List, Dict
import matplotlib.cm as cm


# =============================================================================
# Color schemes
# =============================================================================


def get_contrast_colors(n_contrasts: int, cmap: str = "plasma"):
    """Get colors for different contrast levels."""
    return plt.cm.get_cmap(cmap)(np.linspace(0.2, 0.9, n_contrasts))


def get_sat_colors(n_sat: int, cmap: str = "viridis"):
    """Get colors for different SAT levels."""
    return plt.cm.get_cmap(cmap)(np.linspace(0.1, 0.9, n_sat))


# =============================================================================
# Figure 3 plots: d' vs RT, RT diff, CV, Skewness
# =============================================================================


def plot_dprime_vs_rt(
    ax,
    stats_by_condition: Dict,
    contrast_knots: np.ndarray,
    sat_names: List[str],
    title: str = "d' vs Mean RT",
):
    """
    Plot d' against mean RT.

    One line per contrast level, one point per SAT level.

    Args:
        ax: Matplotlib axis
        stats_by_condition: Dict[contrast][sat_level] -> stats dict
        contrast_knots: Array of contrast values
        sat_names: Names of SAT levels
        title: Plot title
    """
    n_contrasts = len(contrast_knots)
    colors = get_contrast_colors(n_contrasts)

    for c_idx, contrast in enumerate(contrast_knots):
        dprimes = []
        mean_rts = []

        for sat_level in range(len(sat_names)):
            stats = stats_by_condition[contrast][sat_level]
            dprimes.append(stats["dprime"])
            mean_rts.append(stats["rt_combined_mean"])

        ax.plot(
            mean_rts,
            dprimes,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("Mean RT (ms)")
    ax.set_ylabel("d'")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Add SAT level annotations on the highest contrast line
    if len(contrast_knots) > 0:
        contrast = contrast_knots[-1]
        for sat_level, name in enumerate(sat_names):
            stats = stats_by_condition[contrast][sat_level]
            ax.annotate(
                name[:3],
                (stats["rt_combined_mean"], stats["dprime"]),
                textcoords="offset points",
                xytext=(5, 5),
                fontsize=6,
                alpha=0.7,
            )


def plot_rt_difference_vs_sat(
    ax,
    stats_by_condition: Dict,
    contrast_knots: np.ndarray,
    sat_names: List[str],
    title: str = "RT(error) - RT(correct) vs SAT",
):
    """
    Plot RT difference (error - correct) against SAT level.

    One line per contrast level.

    Args:
        ax: Matplotlib axis
        stats_by_condition: Dict[contrast][sat_level] -> stats dict
        contrast_knots: Array of contrast values
        sat_names: Names of SAT levels
        title: Plot title
    """
    n_contrasts = len(contrast_knots)
    n_sat = len(sat_names)
    colors = get_contrast_colors(n_contrasts)

    x = np.arange(n_sat)

    for c_idx, contrast in enumerate(contrast_knots):
        rt_diffs = []
        for sat_level in range(n_sat):
            stats = stats_by_condition[contrast][sat_level]
            rt_diffs.append(stats["rt_diff"])

        ax.plot(
            x,
            rt_diffs,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.5)
    ax.set_xlabel("SAT Level")
    ax.set_ylabel("RT(error) - RT(correct) (ms)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([name[:6] for name in sat_names], rotation=45, ha="right")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)


def plot_cv_vs_sat(
    ax,
    stats_by_condition: Dict,
    contrast_knots: np.ndarray,
    sat_names: List[str],
    title: str = "SD(RT)/Mean(RT) vs SAT",
    which: str = "combined",  # 'correct', 'error', or 'combined'
):
    """
    Plot coefficient of variation against SAT level.

    One line per contrast level.

    Args:
        ax: Matplotlib axis
        stats_by_condition: Dict[contrast][sat_level] -> stats dict
        contrast_knots: Array of contrast values
        sat_names: Names of SAT levels
        title: Plot title
        which: Which RT distribution to use
    """
    n_contrasts = len(contrast_knots)
    n_sat = len(sat_names)
    colors = get_contrast_colors(n_contrasts)

    x = np.arange(n_sat)
    cv_key = f"cv_{which}"

    for c_idx, contrast in enumerate(contrast_knots):
        cvs = []
        for sat_level in range(n_sat):
            stats = stats_by_condition[contrast][sat_level]
            cvs.append(stats[cv_key])

        ax.plot(
            x,
            cvs,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("SAT Level")
    ax.set_ylabel("SD(RT) / Mean(RT)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([name[:6] for name in sat_names], rotation=45, ha="right")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)


def plot_skewness_vs_sat(
    ax,
    stats_by_condition: Dict,
    contrast_knots: np.ndarray,
    sat_names: List[str],
    title: str = "Skewness(RT) vs SAT",
    which: str = "combined",  # 'correct', 'error', or 'combined'
):
    """
    Plot skewness against SAT level.

    One line per contrast level.

    Args:
        ax: Matplotlib axis
        stats_by_condition: Dict[contrast][sat_level] -> stats dict
        contrast_knots: Array of contrast values
        sat_names: Names of SAT levels
        title: Plot title
        which: Which RT distribution to use
    """
    n_contrasts = len(contrast_knots)
    n_sat = len(sat_names)
    colors = get_contrast_colors(n_contrasts)

    x = np.arange(n_sat)
    skew_key = f"skew_{which}"

    for c_idx, contrast in enumerate(contrast_knots):
        skews = []
        for sat_level in range(n_sat):
            stats = stats_by_condition[contrast][sat_level]
            skews.append(stats[skew_key])

        ax.plot(
            x,
            skews,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("SAT Level")
    ax.set_ylabel("Skewness(RT)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels([name[:6] for name in sat_names], rotation=45, ha="right")
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)


# =============================================================================
# Sample distribution histograms
# =============================================================================


def plot_xT_histograms_by_sat(
    axes,
    samples_by_condition: Dict,
    contrast_knots: np.ndarray,
    sat_names: List[str],
    R_s: float,
    bins: int = 80,
):
    """
    Plot x_T histograms: one subplot per SAT level, one histogram per contrast.

    Args:
        axes: Array of matplotlib axes (one per SAT level)
        samples_by_condition: Dict[contrast][sat_level] -> {'x_T': array, 'responses': array}
        contrast_knots: Array of contrast values
        sat_names: Names of SAT levels
        R_s: Threshold value
        bins: Number of histogram bins
    """
    n_contrasts = len(contrast_knots)
    n_sat = len(sat_names)
    colors = get_contrast_colors(n_contrasts)

    # Find global x range
    all_x = []
    for contrast in contrast_knots:
        for sat_level in range(n_sat):
            all_x.extend(samples_by_condition[contrast][sat_level]["x_T"])

    x_range = max(np.abs(all_x).max() * 1.1, R_s * 2.5)
    bin_edges = np.linspace(-x_range, x_range, bins + 1)

    for sat_level, ax in enumerate(axes):
        for c_idx, contrast in enumerate(contrast_knots):
            x_T = samples_by_condition[contrast][sat_level]["x_T"]
            ax.hist(
                x_T,
                bins=bin_edges,
                alpha=0.4,
                color=colors[c_idx],
                density=True,
                label=f"|c|={contrast:.1f}",
            )

        # Draw boundaries
        ax.axvline(R_s, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(-R_s, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)

        ax.set_title(f"{sat_names[sat_level]}")
        ax.set_xlabel("$x_T$")
        ax.set_ylabel("Density")

        if sat_level == 0:
            ax.legend(fontsize=6, loc="upper right")


# =============================================================================
# Noising schedule plot
# =============================================================================


def plot_schedule(
    ax,
    betas: np.ndarray,
    alpha_bars: np.ndarray,
    dt: float,
    tau_offset: Optional[int] = None,
    title: str = "Noising schedule",
):
    """Plot the noising schedule (α̅ and β)."""
    T = len(betas)
    tau_range = np.arange(T + 1)

    ax.plot(tau_range, alpha_bars, "b-", linewidth=2, label="$\\bar{\\alpha}_\\tau$")
    ax.plot(np.arange(T), betas, "r-", linewidth=2, label="$\\beta_\\tau$")

    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    ax.axhline(1, color="gray", linewidth=0.5, alpha=0.5)

    if tau_offset is not None:
        ax.axvline(
            tau_offset,
            color="purple",
            linestyle=":",
            linewidth=2,
            label=f"$\\tau_{{offset}}$={tau_offset}",
        )

    ax.set_xlabel("$\\tau$ (timestep)")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend(loc="right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, T)
    ax.set_ylim(-0.05, 1.05)

    # Secondary axis for ms
    secax = ax.secondary_xaxis(
        "top", functions=(lambda x: x * dt * 1000, lambda x: x / (dt * 1000))
    )
    secax.set_xlabel("Time (ms)")


# =============================================================================
# Example trajectory plot
# =============================================================================


def plot_example_trajectory(
    ax,
    trajectory: np.ndarray,
    R_s: float,
    rt: int,
    dt: float,
    title: str = "Example trajectory",
):
    """
    Plot a single example trajectory (noising or denoising).

    Args:
        ax: Matplotlib axis
        trajectory: Shape (T+1,) - values at each timestep
        R_s: Threshold
        rt: RT in timesteps (-1 if no crossing)
        dt: Time discretization
        title: Plot title
    """
    T = len(trajectory) - 1
    tau = np.arange(T + 1)

    # Color gradient from τ=0 (dark) to τ=T (light)
    colors = plt.cm.magma(np.linspace(0.1, 0.9, T))

    # Plot trajectory segments
    for i in range(T):
        if rt >= 0 and i >= rt:
            linestyle = "-"
            alpha = 1.0
            linewidth = 2
        else:
            linestyle = ":"
            alpha = 0.6
            linewidth = 1.5

        ax.plot(
            [tau[i], tau[i + 1]],
            [trajectory[i], trajectory[i + 1]],
            color=colors[i],
            linestyle=linestyle,
            linewidth=linewidth,
            alpha=alpha,
        )

    # Mark crossing point
    if rt >= 0:
        ax.scatter(
            [rt],
            [trajectory[rt]],
            color="red",
            s=100,
            marker="x",
            linewidths=3,
            zorder=10,
            label=f"Crossing (τ={rt})",
        )

    # Mark start and end
    ax.scatter(
        [0],
        [trajectory[0]],
        color="blue",
        s=80,
        marker="o",
        zorder=10,
        label=f"Start ($x_0$={trajectory[0]:.2f})",
    )
    ax.scatter(
        [T],
        [trajectory[T]],
        color="green",
        s=80,
        marker="s",
        zorder=10,
        label=f"End ($x_T$={trajectory[T]:.2f})",
    )

    # Thresholds
    ax.axhline(R_s, color="black", linestyle="--", linewidth=2, label=f"$\\pm R_s$")
    ax.axhline(-R_s, color="black", linestyle="--", linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    ax.set_xlabel("$\\tau$ (timestep)")
    ax.set_ylabel("$x$")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="best")
    ax.set_xlim(0, T)

    y_max = max(np.abs(trajectory).max() * 1.2, R_s * 1.5)
    ax.set_ylim(-y_max, y_max)
    ax.grid(True, alpha=0.3)

    # Secondary axis
    secax = ax.secondary_xaxis(
        "top", functions=(lambda x: x * dt * 1000, lambda x: x / (dt * 1000))
    )
    secax.set_xlabel("Time (ms)")


# =============================================================================
# RT distribution comparison
# =============================================================================


def plot_rt_histograms_comparison(
    ax,
    rts_correct: np.ndarray,
    rts_error: np.ndarray,
    title: str = "RT distributions",
    bins: int = 50,
):
    """
    Plot overlaid RT histograms for correct and error responses.
    """
    all_rts = np.concatenate([rts_correct, rts_error])
    rt_max = np.percentile(all_rts, 99) * 1.1
    bin_edges = np.linspace(0, rt_max, bins + 1)

    ax.hist(
        rts_correct,
        bins=bin_edges,
        alpha=0.6,
        color="green",
        density=True,
        label=f"Correct (n={len(rts_correct)})",
    )
    ax.hist(
        rts_error,
        bins=bin_edges,
        alpha=0.6,
        color="red",
        density=True,
        label=f"Error (n={len(rts_error)})",
    )

    # Mean lines
    ax.axvline(np.mean(rts_correct), color="darkgreen", linestyle="--", linewidth=2)
    ax.axvline(np.mean(rts_error), color="darkred", linestyle="--", linewidth=2)

    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(fontsize=8)


# =============================================================================
# Target distribution histogram
# =============================================================================


def plot_target_distribution(
    ax,
    x_T: np.ndarray,
    responses: np.ndarray,
    R_s: float,
    title: str = "Target distribution $x_T$",
    bins: int = 100,
    alpha: float = 0.7,
):
    """Plot 1D histogram of target samples, showing bimodal structure."""
    x_correct = x_T[responses == 1]
    x_error = x_T[responses == 0]

    x_range = max(np.abs(x_T).max() * 1.1, R_s * 3)
    bin_edges = np.linspace(-x_range, x_range, bins + 1)

    ax.hist(
        x_correct,
        bins=bin_edges,
        alpha=alpha,
        color="green",
        label=f"Correct n={len(x_correct)}",
        density=True,
    )
    ax.hist(
        x_error,
        bins=bin_edges,
        alpha=alpha,
        color="red",
        label=f"Error n={len(x_error)}",
        density=True,
    )

    ax.axvline(R_s, color="black", linestyle="--", linewidth=2)
    ax.axvline(-R_s, color="black", linestyle="--", linewidth=2)
    ax.axvline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)

    ax.set_xlabel("$x_T$")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)
