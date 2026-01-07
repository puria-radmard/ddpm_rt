"""
Demo script for visualizing target distribution in diffusion-based RT modeling.

Creates a 4×2 mosaic:
| x_T scatter | x_0 scatter + ellipse | Spline (dual axes) | Trajectories |
| Error hist  | RT hist               | Schedule           | 2D hist      |
"""

import numpy as np
import matplotlib.pyplot as plt

from utils.circular import (
    load_config,
    create_noising_schedule,
    create_error_rt_spline,
    sample_error_and_rt,
    ancestral_sample_targets,
    forward_noise_to_tau,
    forward_noise_trajectory,
    compute_empirical_rt,
)
from plotting.circular import (
    plot_samples_scatter,
    plot_noised_samples_with_ellipse,
    plot_error_histogram,
    plot_rt_histogram,
    plot_2d_histogram,
    plot_spline,
    plot_schedule,
    plot_trajectories,
)


def main():
    # =========================================================================
    # Load configuration
    # =========================================================================
    config = load_config("config.yaml")

    # Extract parameters
    SEED = config["seed"]
    T = config["diffusion"]["T"]
    # BETA_START = config['diffusion']['beta_start']
    # BETA_END = config['diffusion']['beta_end']
    BETA_TIME_KNOTS = config["diffusion"]["beta_time_knots"]
    BETA_VALS = config["diffusion"]["beta_vals"]
    DT = config["time"]["dt"]
    TAU_OFFSET = config["time"]["tau_offset"]
    R_S = config["geometry"]["R_s"]
    SIGMA_ANGULAR = config["error"]["sigma_angular"]
    GAMMA_SHAPE = config["rt"]["gamma_shape"]
    EUCLIDEAN_ERRORS_DEG = np.array(config["figure_7c"]["euclidean_errors_deg"])
    RTS_MS = np.array(config["figure_7c"]["rts_ms"])
    R_ANNULUS_DEG = config["figure_7c"]["R_annulus_deg"]
    N_SAMPLES = config["demo"]["n_samples"]
    NUM_TRAJECTORIES = config["demo"]["num_trajectories"]

    THETA_TRUE = 0.0  # Fixed for demo visualization

    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("DIFFUSION RT MODEL - DEMO")
    print("=" * 60)

    # =========================================================================
    # Setup
    # =========================================================================
    print("\nSetting up diffusion schedule and spline...")

    betas, alpha_bars = create_noising_schedule(T, BETA_TIME_KNOTS, BETA_VALS)
    spline_func, angular_errors_data = create_error_rt_spline(
        EUCLIDEAN_ERRORS_DEG, RTS_MS, R_ANNULUS_DEG
    )

    print(f"  Schedule: T={T}, β ∈ {BETA_VALS}]")
    print(f"  α̅_0 = {alpha_bars[0]:.6f}, α̅_T = {alpha_bars[T]:.6f}")
    print(f"  τ_offset = {TAU_OFFSET} (RT buffer)")
    print(f"  Angular error knots (deg): {np.rad2deg(angular_errors_data).round(2)}")

    # =========================================================================
    # Generate samples
    # =========================================================================
    print(f"\nGenerating {N_SAMPLES} samples...")

    # Sample errors and RTs
    errors, rts_timesteps, rts_seconds = sample_error_and_rt(
        N_SAMPLES, SIGMA_ANGULAR, spline_func, GAMMA_SHAPE, DT, TAU_OFFSET, rng
    )

    # Generate target samples via ancestral sampling
    x_T, x_RT, rts_clamped = ancestral_sample_targets(
        errors, rts_timesteps, alpha_bars, R_S, THETA_TRUE, rng
    )

    # Apply full noising to get x_0
    x_0, _ = forward_noise_to_tau(x_T, tau=0, alpha_bars=alpha_bars, rng=rng)

    # Generate trajectories for a subset
    traj_indices = rng.choice(N_SAMPLES, NUM_TRAJECTORIES, replace=False)
    trajectories = forward_noise_trajectory(x_T[traj_indices], alpha_bars, rng)
    traj_rts = rts_clamped[traj_indices]

    # Statistics
    radii_T = np.linalg.norm(x_T, axis=1)
    radii_0 = np.linalg.norm(x_0, axis=1)

    print(
        f"  Mean |x_T|: {radii_T.mean():.2f} (range: [{radii_T.min():.2f}, {radii_T.max():.2f}])"
    )
    print(f"  Mean |x_0|: {radii_0.mean():.2f} (expected ~√2 = {np.sqrt(2):.2f})")
    print(f"  x_0 std: {x_0.std():.3f} (expected: {np.sqrt(1-alpha_bars[0]):.3f})")
    print(
        f"  Mean RT: {rts_seconds.mean()*1000:.1f} ms = {rts_timesteps.mean():.1f} timesteps"
    )
    print(
        f"  RT range: [{rts_seconds.min()*1000:.0f}, {rts_seconds.max()*1000:.0f}] ms"
    )

    # =========================================================================
    # Create figure
    # =========================================================================
    print("\nCreating plots...")

    fig = plt.figure(figsize=(20, 10))

    mosaic = [
        ["scatter_T", "scatter_0", "spline", "trajectories"],
        ["hist_error", "hist_rt", "schedule", "hist_2d"],
    ]
    axes = fig.subplot_mosaic(mosaic)

    # Color normalization for RT
    vmin, vmax = 0, T

    # -------------------------------------------------------------------------
    # Row 1, Col 1: Target samples x_T
    # -------------------------------------------------------------------------
    sc = plot_samples_scatter(
        axes["scatter_T"],
        x_T,
        rts_clamped,
        R_S,
        title=f"Target samples $x_T$ (n={N_SAMPLES})",
        cmap="magma",
        show_threshold=True,
        show_arrow=True,
        theta_true=THETA_TRUE,
        vmin=vmin,
        vmax=vmax,
        # xlim=(-20, 20), ylim=(-20, 20)
    )
    if sc is not None:
        cbar = plt.colorbar(sc, ax=axes["scatter_T"])
        cbar.set_label("RT (timesteps)")

    # -------------------------------------------------------------------------
    # Row 1, Col 2: Fully noised x_0 with ellipse
    # -------------------------------------------------------------------------
    sc = plot_noised_samples_with_ellipse(
        axes["scatter_0"],
        x_0,
        rts_clamped,
        title=f"Fully noised $x_0$ (α̅_0={alpha_bars[0]:.4f})",
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
    )
    if sc is not None:
        cbar = plt.colorbar(sc, ax=axes["scatter_0"])
        cbar.set_label("RT (timesteps)")

    # -------------------------------------------------------------------------
    # Row 1, Col 3: Error-RT spline
    # -------------------------------------------------------------------------
    plot_spline(
        axes["spline"],
        spline_func,
        angular_errors_data,
        EUCLIDEAN_ERRORS_DEG,
        RTS_MS,
        R_ANNULUS_DEG,
        title="Error → RT relationship",
        max_angular_error=0.35,
    )

    # -------------------------------------------------------------------------
    # Row 1, Col 4: Trajectories
    # -------------------------------------------------------------------------
    plot_trajectories(
        axes["trajectories"],
        trajectories,
        R_S,
        traj_rts,
        title=f"Forward noising trajectories (n={NUM_TRAJECTORIES})",
        cmap="magma",
        num_trajectories=NUM_TRAJECTORIES,
        theta_true=THETA_TRUE,
    )
    # axes['trajectories'].set_xlim(-20, 20)
    # axes['trajectories'].set_ylim(-20, 20)

    # -------------------------------------------------------------------------
    # Row 2, Col 1: Error histogram
    # -------------------------------------------------------------------------
    plot_error_histogram(
        axes["hist_error"],
        errors,
        SIGMA_ANGULAR,
        R_ANNULUS_DEG,
        title=f"Angular error (σ={np.rad2deg(SIGMA_ANGULAR):.1f}°)",
        color="seagreen",
        show_theory=True,
    )
    # axes['hist_error'].set_xlim(-25, 25)

    # -------------------------------------------------------------------------
    # Row 2, Col 2: RT histogram
    # -------------------------------------------------------------------------
    plot_rt_histogram(
        axes["hist_rt"],
        rts_seconds,
        DT,
        title=f"RT distribution (Gamma k={GAMMA_SHAPE})",
        color="darkorange",
    )

    # -------------------------------------------------------------------------
    # Row 2, Col 3: Noising schedule
    # -------------------------------------------------------------------------
    plot_schedule(
        axes["schedule"],
        betas,
        alpha_bars,
        DT,
        rts_clamped,
        TAU_OFFSET,
        title="Noising schedule",
    )

    # -------------------------------------------------------------------------
    # Row 2, Col 4: 2D histogram
    # -------------------------------------------------------------------------
    plot_2d_histogram(
        axes["hist_2d"],
        errors,
        rts_seconds,
        R_ANNULUS_DEG,
        DT,
        title="Joint error-RT distribution",
        cmap="Blues",
        bins=60,
    )

    # =========================================================================
    # Finalize
    # =========================================================================
    plt.tight_layout()
    plt.savefig("demo_target_distribution.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved figure to demo_target_distribution.png")
    plt.show()

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Diffusion: T={T}, dt={DT*1000:.0f}ms")
    print(f"Geometry: R_s={R_S}, θ_true={np.rad2deg(THETA_TRUE):.0f}°")
    print(f"Error: σ={SIGMA_ANGULAR:.4f} rad = {np.rad2deg(SIGMA_ANGULAR):.2f}°")
    print(f"RT: Gamma(k={GAMMA_SHAPE}), mean={rts_seconds.mean()*1000:.1f}ms")
    print(f"Samples: {N_SAMPLES}, mean |x_T|={radii_T.mean():.2f}")


if __name__ == "__main__":
    main()
