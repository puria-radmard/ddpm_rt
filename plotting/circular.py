"""
Reusable plotting functions for diffusion-based RT modeling.

All plotting functions are designed to be composable and reusable
between demo.py and train.py.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.colors import Normalize
from typing import Optional, Tuple
import matplotlib.cm as cm


# =============================================================================
# Unit conversion helpers for dual axes
# =============================================================================


def add_euclidean_axis(ax, R_annulus_deg: float, axis: str = "x"):
    """Add secondary axis showing Euclidean error (degrees) from angular error."""
    if axis == "x":
        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: x
                * np.sqrt(2)
                * R_annulus_deg,  # angular (rad) -> euclidean (deg)
                lambda x: x
                / (np.sqrt(2) * R_annulus_deg),  # euclidean (deg) -> angular (rad)
            ),
        )
        secax.set_xlabel("Euclidean error (deg)")
    else:
        secax = ax.secondary_yaxis(
            "right",
            functions=(
                lambda x: x * np.sqrt(2) * R_annulus_deg,
                lambda x: x / (np.sqrt(2) * R_annulus_deg),
            ),
        )
        secax.set_ylabel("Euclidean error (deg)")
    return secax


def add_timestep_axis(ax, dt: float, axis: str = "x"):
    """Add secondary axis showing timesteps from milliseconds."""
    if axis == "x":
        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: x / (dt * 1000),  # ms -> timesteps
                lambda x: x * dt * 1000,  # timesteps -> ms
            ),
        )
        secax.set_xlabel("RT (timesteps)")
    else:
        secax = ax.secondary_yaxis(
            "right", functions=(lambda x: x / (dt * 1000), lambda x: x * dt * 1000)
        )
        secax.set_ylabel("RT (timesteps)")
    return secax


def add_ms_axis(ax, dt: float, axis: str = "x"):
    """Add secondary axis showing milliseconds from timesteps."""
    if axis == "x":
        secax = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: x * dt * 1000,  # timesteps -> ms
                lambda x: x / (dt * 1000),  # ms -> timesteps
            ),
        )
        secax.set_xlabel("Time (ms)")
    else:
        secax = ax.secondary_yaxis(
            "right", functions=(lambda x: x * dt * 1000, lambda x: x / (dt * 1000))
        )
        secax.set_ylabel("Time (ms)")
    return secax


# =============================================================================
# Scatter plots
# =============================================================================


def plot_samples_scatter(
    ax,
    x: np.ndarray,
    rts: np.ndarray,
    R_s: float,
    title: str = "Samples",
    cmap: str = "magma",
    show_threshold: bool = True,
    show_arrow: bool = False,
    theta_true: float = 0.0,
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: float = 0.5,
    s: float = 8,
    xlim: Optional[Tuple[float, float]] = None,
    ylim: Optional[Tuple[float, float]] = None,
):
    """
    Scatter plot of 2D samples colored by RT.

    Args:
        ax: Matplotlib axis
        x: Samples, shape (n_samples, 2)
        rts: RT values for coloring, shape (n_samples,)
        R_s: Crossing radius
        title: Plot title
        cmap: Colormap name
        show_threshold: Whether to show the crossing circle
        show_arrow: Whether to show arrow indicating true direction
        theta_true: True stimulus angle (radians)
        vmin, vmax: Color normalization bounds
        alpha: Point transparency
        s: Point size
        xlim, ylim: Axis limits

    Returns:
        sc: Scatter plot object (for colorbar)
    """
    # Handle samples that never crossed (RT = -1) by coloring them black
    colors = rts.astype(float).copy()
    valid_mask = rts >= 0

    # Plot invalid samples in black first
    if not np.all(valid_mask):
        ax.scatter(
            x[~valid_mask, 0],
            x[~valid_mask, 1],
            c="black",
            alpha=alpha,
            s=s,
            label="No crossing",
        )

    # Plot valid samples with colormap
    if np.any(valid_mask):
        sc = ax.scatter(
            x[valid_mask, 0],
            x[valid_mask, 1],
            c=colors[valid_mask],
            cmap=cmap,
            alpha=alpha,
            s=s,
            vmin=vmin,
            vmax=vmax,
        )
    else:
        sc = None

    # Threshold circle
    if show_threshold:
        circle = plt.Circle(
            (0, 0),
            R_s,
            fill=False,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"$R_s$={R_s}",
        )
        ax.add_patch(circle)

    # Arrow for true direction
    if show_arrow:
        ax.arrow(
            0,
            0,
            R_s * 0.7 * np.cos(theta_true),
            R_s * 0.7 * np.sin(theta_true),
            head_width=0.3,
            head_length=0.2,
            fc="red",
            ec="red",
        )

    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)

    if xlim:
        ax.set_xlim(xlim)
    if ylim:
        ax.set_ylim(ylim)

    return sc


def plot_noised_samples_with_ellipse(
    ax,
    x_0: np.ndarray,
    rts: np.ndarray,
    title: str = "Fully noised $x_0$",
    cmap: str = "magma",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    alpha: float = 0.5,
    s: float = 8,
):
    """
    Scatter plot of noised samples with empirical mean and covariance ellipse.

    Args:
        ax: Matplotlib axis
        x_0: Noised samples, shape (n_samples, 2)
        rts: RT values for coloring, shape (n_samples,)
        title: Plot title
        cmap: Colormap
        vmin, vmax: Color normalization bounds
        alpha: Point transparency
        s: Point size

    Returns:
        sc: Scatter plot object
    """
    # Handle invalid RTs
    colors = rts.astype(float).copy()
    valid_mask = rts >= 0

    # Plot
    if not np.all(valid_mask):
        ax.scatter(
            x_0[~valid_mask, 0], x_0[~valid_mask, 1], c="black", alpha=alpha, s=s
        )

    if np.any(valid_mask):
        sc = ax.scatter(
            x_0[valid_mask, 0],
            x_0[valid_mask, 1],
            c=colors[valid_mask],
            cmap=cmap,
            alpha=alpha,
            s=s,
            vmin=vmin,
            vmax=vmax,
        )
    else:
        sc = None

    # Compute empirical mean and covariance
    mean = np.mean(x_0, axis=0)
    cov = np.cov(x_0.T)

    # Plot mean
    ax.scatter(
        [mean[0]],
        [mean[1]],
        c="red",
        s=100,
        marker="x",
        linewidths=2,
        label=f"Mean ({mean[0]:.2f}, {mean[1]:.2f})",
    )

    # Plot covariance ellipse (2 std)
    eigenvalues, eigenvectors = np.linalg.eig(cov)
    angle = np.degrees(np.arctan2(eigenvectors[1, 0], eigenvectors[0, 0]))
    width, height = 2 * 2 * np.sqrt(eigenvalues)  # 2 std

    ellipse = Ellipse(
        mean,
        width,
        height,
        angle=angle,
        fill=False,
        color="green",
        linewidth=2,
        linestyle="-",
        label=f"2σ ellipse",
    )
    ax.add_patch(ellipse)

    # Unit circle for reference
    circle = plt.Circle(
        (0, 0),
        1,
        fill=False,
        color="blue",
        linestyle=":",
        linewidth=1.5,
        label="Unit circle",
    )
    ax.add_patch(circle)

    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)
    ax.set_xlim(-4, 4)
    ax.set_ylim(-4, 4)
    ax.legend(loc="upper right", fontsize=8)

    return sc


# =============================================================================
# Histograms
# =============================================================================


def plot_error_histogram(
    ax,
    errors: np.ndarray,
    sigma_angular: float,
    R_annulus_deg: float,
    title: str = "Angular error distribution",
    color: str = "seagreen",
    bins: int = 60,
    density: bool = True,
    label: Optional[str] = None,
    show_theory: bool = True,
    alpha: float = 0.7,
):
    """
    Histogram of angular errors with optional theoretical normal overlay.

    Args:
        ax: Matplotlib axis
        errors: Angular errors in radians, shape (n_samples,)
        sigma_angular: Theoretical std (radians)
        R_annulus_deg: For dual axis conversion
        title: Plot title
        color: Histogram color
        bins: Number of bins
        density: Whether to normalize
        label: Legend label for histogram
        show_theory: Whether to show theoretical normal
        alpha: Histogram transparency

    Returns:
        secax: Secondary axis object
    """
    errors_deg = np.rad2deg(errors[~np.isnan(errors)])

    ax.hist(
        errors_deg,
        bins=bins,
        density=density,
        alpha=alpha,
        color=color,
        edgecolor="black",
        linewidth=0.5,
        label=label,
    )

    if show_theory:
        from scipy.stats import norm

        x_theory = np.linspace(-40, 40, 200)
        sigma_deg = np.rad2deg(sigma_angular)
        y_theory = norm.pdf(x_theory, 0, sigma_deg)
        ax.plot(
            x_theory,
            y_theory,
            "r-",
            linewidth=2,
            label=f"$\\mathcal{{N}}(0, {sigma_deg:.1f}°)$",
        )
        ax.legend(loc="upper right", fontsize=8)

    ax.set_xlabel("Angular error (degrees)")
    ax.set_ylabel("Density" if density else "Count")
    ax.set_title(title)
    ax.axvline(0, color="gray", linestyle="--", alpha=0.5)

    # Add secondary axis for Euclidean error
    # Convert degrees to radians for the conversion function
    secax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: np.deg2rad(x) * np.sqrt(2) * R_annulus_deg,
            lambda x: np.rad2deg(x / (np.sqrt(2) * R_annulus_deg)),
        ),
    )
    secax.set_xlabel("Euclidean error (deg)")

    return secax


def plot_rt_histogram(
    ax,
    rts_seconds: np.ndarray,
    dt: float,
    title: str = "RT distribution",
    color: str = "darkorange",
    bins: int = 60,
    density: bool = True,
    label: Optional[str] = None,
    alpha: float = 0.7,
):
    """
    Histogram of reaction times.

    Args:
        ax: Matplotlib axis
        rts_seconds: RTs in seconds, shape (n_samples,)
        dt: Time discretization (seconds per timestep)
        title: Plot title
        color: Histogram color
        bins: Number of bins
        density: Whether to normalize
        label: Legend label
        alpha: Histogram transparency

    Returns:
        secax: Secondary axis object
    """
    rts_ms = rts_seconds[~np.isnan(rts_seconds)] * 1000

    ax.hist(
        rts_ms,
        bins=bins,
        density=density,
        alpha=alpha,
        color=color,
        edgecolor="black",
        linewidth=0.5,
        label=label,
    )

    mean_rt = np.mean(rts_ms)
    std_rt = np.std(rts_ms)
    ax.axvline(
        mean_rt,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Mean = {mean_rt:.0f} ms",
    )
    ax.axvline(mean_rt - std_rt, color="red", linestyle=":", linewidth=1.5, alpha=0.7)
    ax.axvline(
        mean_rt + std_rt,
        color="red",
        linestyle=":",
        linewidth=1.5,
        alpha=0.7,
        label=f"Std = {std_rt:.0f} ms",
    )

    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Density" if density else "Count")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)

    # Add secondary axis for timesteps
    secax = add_timestep_axis(ax, dt, axis="x")

    return secax


def plot_2d_histogram(
    ax,
    errors: np.ndarray,
    rts_seconds: np.ndarray,
    R_annulus_deg: float,
    dt: float,
    title: str = "Joint error-RT distribution",
    cmap: str = "Blues",
    bins: int = 60,
):
    """
    2D histogram of error vs RT.

    Args:
        ax: Matplotlib axis
        errors: Angular errors in radians
        rts_seconds: RTs in seconds
        R_annulus_deg: For axis conversion
        dt: Time discretization
        title: Plot title
        cmap: Colormap
        bins: Number of bins per dimension

    Returns:
        secax_x, secax_y: Secondary axis objects
    """
    # Filter out NaN values
    valid = ~(np.isnan(errors) | np.isnan(rts_seconds))
    errors_deg = np.rad2deg(errors[valid])
    rts_ms = rts_seconds[valid] * 1000

    h = ax.hist2d(rts_ms, errors_deg, bins=bins, cmap=cmap, density=True)
    plt.colorbar(h[3], ax=ax, label="Density")

    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Angular error (deg)")
    ax.set_title(title)

    # Add secondary axes
    secax_x = add_timestep_axis(ax, dt, axis="x")
    secax_y = ax.secondary_yaxis(
        "right",
        functions=(
            lambda x: np.deg2rad(x) * np.sqrt(2) * R_annulus_deg,
            lambda x: np.rad2deg(x / (np.sqrt(2) * R_annulus_deg)),
        ),
    )
    secax_y.set_ylabel("Euclidean error (deg)")

    return secax_x, secax_y


# =============================================================================
# Spline plot
# =============================================================================


def plot_spline(
    ax,
    spline_func,
    angular_errors_data: np.ndarray,
    euclidean_errors_deg: np.ndarray,
    rts_ms: np.ndarray,
    R_annulus_deg: float,
    title: str = "Error → RT spline",
    max_angular_error: float = 0.3,
):
    """
    Plot the error-RT spline relationship.

    Args:
        ax: Matplotlib axis
        spline_func: The spline function
        angular_errors_data: Angular error knots (radians)
        euclidean_errors_deg: Original Euclidean errors (degrees)
        rts_ms: RT values at knots (ms)
        R_annulus_deg: Annulus radius for axis conversion
        title: Plot title
        max_angular_error: Maximum error to plot (radians)

    Returns:
        secax: Secondary axis object
    """
    # Plot spline
    angular_errors_plot = np.linspace(0, max_angular_error, 100)
    rts_plot_sec = spline_func(angular_errors_plot)
    ax.plot(
        np.rad2deg(angular_errors_plot),
        rts_plot_sec * 1000,
        "b-",
        linewidth=2,
        label="Linear spline",
    )

    # Plot data points
    ax.scatter(
        np.rad2deg(angular_errors_data),
        rts_ms,
        c="red",
        s=120,
        zorder=5,
        marker="o",
        edgecolors="black",
        label="Data (Fig 7c)",
    )

    # Annotate with original Euclidean values
    for i, (ang, rt, euc) in enumerate(
        zip(angular_errors_data, rts_ms, euclidean_errors_deg)
    ):
        ax.annotate(
            f"{euc}° Euc",
            (np.rad2deg(ang), rt),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=7,
            alpha=0.7,
        )

    ax.set_xlabel("|Angular error| (degrees)")
    ax.set_ylabel("Mean RT (ms)")
    ax.set_title(title)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, np.rad2deg(max_angular_error))

    # Add secondary axis
    secax = ax.secondary_xaxis(
        "top",
        functions=(
            lambda x: np.deg2rad(x) * np.sqrt(2) * R_annulus_deg,
            lambda x: np.rad2deg(x / (np.sqrt(2) * R_annulus_deg)),
        ),
    )
    secax.set_xlabel("Euclidean error (deg)")

    return secax


# =============================================================================
# Noising schedule plot
# =============================================================================


def plot_schedule(
    ax,
    betas: np.ndarray,
    alpha_bars: np.ndarray,
    dt: float,
    rts_clamped: Optional[np.ndarray] = None,
    tau_offset: Optional[int] = None,
    title: str = "Noising schedule",
):
    """
    Plot the noising schedule (α̅ and β).

    Args:
        ax: Matplotlib axis
        betas: β values, shape (T,)
        alpha_bars: α̅ values, shape (T+1,)
        dt: Time discretization
        rts_clamped: Optional RT values to highlight range
        tau_offset: Optional offset marking where RTs start
        title: Plot title

    Returns:
        secax: Secondary axis object
    """
    T = len(betas)
    tau_range = np.arange(T + 1)

    ax.plot(tau_range, alpha_bars, "b-", linewidth=2, label="$\\bar{\\alpha}_\\tau$")
    ax.plot(np.arange(T), betas, "r-", linewidth=2, label="$\\beta_\\tau$")

    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    ax.axhline(1, color="gray", linewidth=0.5, alpha=0.5)

    # Mark tau_offset if provided
    if tau_offset is not None:
        ax.axvline(
            tau_offset,
            color="purple",
            linestyle=":",
            linewidth=2,
            label=f"$\\tau_{{offset}}$={tau_offset}",
        )

    # Highlight RT range if provided
    if rts_clamped is not None:
        valid_rts = rts_clamped[rts_clamped >= 0]
        if len(valid_rts) > 0:
            rt_min, rt_max = np.percentile(valid_rts, [5, 95])
            ax.axvspan(
                rt_min, rt_max, alpha=0.2, color="green", label="RT range (5-95%)"
            )

    ax.set_xlabel("$\\tau$ (timestep)")
    ax.set_ylabel("Value")
    ax.set_title(title)
    ax.legend(loc="right", fontsize=8)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, T)
    ax.set_ylim(-0.05, 1.05)

    # Add secondary axis for milliseconds
    secax = add_ms_axis(ax, dt, axis="x")

    return secax


# =============================================================================
# Trajectory plot
# =============================================================================


def plot_trajectories(
    ax,
    trajectories: np.ndarray,
    R_s: float,
    rts: np.ndarray,
    title: str = "Denoising trajectories",
    cmap: str = "magma",
    num_trajectories: int = 16,
    theta_true: float = None,
):
    """
    Plot denoising trajectories with solid/dotted style based on crossing.

    - Solid: inside R_s (before crossing during denoising)
    - Dotted: outside R_s (after crossing, or if never crossed)

    Args:
        ax: Matplotlib axis
        trajectories: shape (T+1, n_samples, 2)
        R_s: Crossing radius
        rts: RT values, shape (n_samples,)
        title: Plot title
        cmap: Colormap for coloring by RT
        num_trajectories: Number of trajectories to plot
        theta_true: True target angle (if provided, draws reference arrow)

    Returns:
        None
    """
    T_plus_1, n_samples, _ = trajectories.shape
    T = T_plus_1 - 1

    # Select subset of trajectories
    indices = np.random.choice(
        n_samples, min(num_trajectories, n_samples), replace=False
    )

    # Setup colormap
    valid_rts = rts[rts >= 0]
    if len(valid_rts) > 0:
        norm = Normalize(vmin=valid_rts.min(), vmax=valid_rts.max())
    else:
        norm = Normalize(vmin=0, vmax=T)
    cmap_obj = cm.get_cmap(cmap)

    for idx in indices:
        traj = trajectories[:, idx, :]  # (T+1, 2)
        rt = rts[idx]

        # Compute radii at each timestep
        radii = np.linalg.norm(traj, axis=1)  # (T+1,)

        # Color based on RT
        if rt >= 0:
            color = cmap_obj(norm(rt))
        else:
            color = "black"

        # Find crossing point
        if rt >= 0:
            crossing_idx = rt
        else:
            crossing_idx = T + 1  # Never crossed

        # Plot trajectory in segments
        for tau in range(T):
            x_start, x_end = traj[tau], traj[tau + 1]

            # Inside circle (tau < crossing): solid
            # Outside circle (tau >= crossing): dotted
            if tau < crossing_idx:
                linestyle = "-"
                alpha = 0.8
            else:
                linestyle = ":"
                alpha = 0.4

            ax.plot(
                [x_start[0], x_end[0]],
                [x_start[1], x_end[1]],
                color=color,
                linestyle=linestyle,
                linewidth=1,
                alpha=alpha,
            )

        # Mark start point (τ=0)
        ax.scatter([traj[0, 0]], [traj[0, 1]], c=[color], marker="o", s=20, alpha=0.8)

        # Mark crossing point if it exists
        if rt >= 0:
            ax.scatter(
                [traj[rt, 0]], [traj[rt, 1]], c=[color], marker="x", s=40, linewidths=2
            )

    # Draw threshold circle
    circle = plt.Circle(
        (0, 0),
        R_s,
        fill=False,
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"$R_s$={R_s}",
    )
    ax.add_patch(circle)

    # Draw true direction arrow only if theta_true is provided
    if theta_true is not None:
        ax.arrow(
            0,
            0,
            R_s * 0.7 * np.cos(theta_true),
            R_s * 0.7 * np.sin(theta_true),
            head_width=0.3,
            head_length=0.2,
            fc="red",
            ec="red",
        )

    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.3)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)
    ax.legend(loc="upper right", fontsize=8)


# =============================================================================
# Loss plots (for training)
# =============================================================================


def plot_loss_by_timestep(
    ax,
    losses_by_timestep: np.ndarray,
    steps: np.ndarray,
    T: int,
    dt: float,
    title: str = "Loss by timestep",
    cmap: str = "magma",
):
    """
    Plot training loss for each timestep.

    Args:
        ax: Matplotlib axis
        losses_by_timestep: shape (num_logged_steps, T)
        steps: Training step numbers, shape (num_logged_steps,)
        T: Number of timesteps
        dt: Time discretization
        title: Plot title
        cmap: Colormap (τ=0 should be dark/black)
    """
    cmap_obj = cm.get_cmap(cmap)
    norm = Normalize(vmin=0, vmax=T - 1)

    for tau in range(T):
        color = cmap_obj(norm(tau))
        ax.plot(
            steps, losses_by_timestep[:, tau], color=color, alpha=0.7, linewidth=0.8
        )

    ax.set_xlabel("Training step")
    ax.set_ylabel("MSE Loss")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

    # Add colorbar
    sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax)
    cbar.set_label("$\\tau$ (timestep)")


def plot_loss_averaged(
    ax,
    avg_losses: np.ndarray,
    steps: np.ndarray,
    title: str = "Average loss",
):
    """
    Plot timestep-averaged training loss.

    Args:
        ax: Matplotlib axis
        avg_losses: shape (num_logged_steps,)
        steps: Training step numbers
        title: Plot title
    """
    ax.plot(steps, avg_losses, "b-", linewidth=2)
    ax.set_xlabel("Training step")
    ax.set_ylabel("MSE Loss (avg over τ)")
    ax.set_title(title)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
