"""
Demo script for diffusion-based RT modeling (Binary 2AFC).

Reproduces Figure 3 from Rafiei & Rahnev (2021) using target distributions:
1. d' vs Mean RT (one line per contrast, one point per SAT)
2. RT(error) - RT(correct) vs SAT (one line per contrast)
3. SD(RT)/Mean(RT) vs SAT (one line per contrast) - analytical
4. Skewness(RT) vs SAT (one line per contrast) - analytical

Also shows:
- x_T histograms by SAT level (one subplot per SAT, one histogram per contrast)
- Noising schedule
- Example denoising trajectory
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# Shared utilities
from utils.circular import (
    load_config,
    create_noising_schedule,
)

# Binary-specific utilities
from utils.binary import (
    ConditionParameters,
    sample_response_and_rt_conditioned,
    ancestral_sample_targets_binary,
    forward_noise_trajectory_binary,
)

# Plotting functions
from plotting.binary import (
    plot_dprime_vs_rt,
    plot_rt_difference_vs_sat,
    plot_cv_vs_sat,
    plot_skewness_vs_sat,
    plot_xT_histograms_by_sat,
    plot_schedule,
    plot_example_trajectory,
    get_contrast_colors
)


def main():
    # =========================================================================
    # Load configuration
    # =========================================================================
    config = load_config("config_binary.yaml")

    SEED = config["seed"]
    T = config["diffusion"]["T"]
    BETA_TIME_KNOTS = config["diffusion"]["beta_time_knots"]
    BETA_VALS = config["diffusion"]["beta_vals"]
    DT = config["time"]["dt"]
    TAU_OFFSET = config["time"]["tau_offset"]
    R_S = config["geometry"]["R_s"]
    N_SAMPLES = config["demo"]["n_samples"]

    rng = np.random.default_rng(SEED)

    print("=" * 70)
    print("DIFFUSION RT MODEL (BINARY 2AFC) - DEMO")
    print("Reproducing Rafiei & Rahnev (2021) Figure 3 with target distributions")
    print("=" * 70)

    # =========================================================================
    # Setup
    # =========================================================================
    print("\nSetting up...")

    cond_params = ConditionParameters(config)
    n_sat = cond_params.n_sat_levels
    contrast_knots = cond_params.contrast_knots  # Positive only
    n_contrasts = len(contrast_knots)

    print(f"  SAT levels: {n_sat} ({', '.join(cond_params.sat_names)})")
    print(f"  Contrast knots: {contrast_knots} (symmetric around 0)")

    betas, alpha_bars = create_noising_schedule(T, BETA_TIME_KNOTS, BETA_VALS)

    print(f"  Diffusion: T={T}, dt={DT*1000:.1f}ms")
    print(f"  Threshold: R_s=±{R_S}")

    # =========================================================================
    # Compute analytical statistics for each condition
    # =========================================================================
    print("\nComputing analytical statistics...")

    stats_by_condition = defaultdict(dict)

    for contrast in contrast_knots:
        for sat_level in range(n_sat):
            stats = cond_params.get_analytical_stats(sat_level, contrast)
            stats_by_condition[contrast][sat_level] = stats

    # Print summary table
    print("\n" + "-" * 70)
    print(
        f"{'SAT':<12} {'|c|':<6} {'p_cor':<7} {'d\'':<7} {'RT_c':<7} {'RT_e':<7} {'Δ RT':<8} {'CV':<7} {'Skew':<7}"
    )
    print("-" * 70)

    for sat_level in range(n_sat):
        for c_idx, contrast in enumerate(contrast_knots):
            s = stats_by_condition[contrast][sat_level]
            name = cond_params.sat_names[sat_level] if c_idx == 0 else ""
            print(
                f"{name:<12} {contrast:<6.2f} {s['p_correct']:<7.2f} {s['dprime']:<7.2f} "
                f"{s['rt_correct_mean']:<7.0f} {s['rt_error_mean']:<7.0f} "
                f"{s['rt_diff']:<+8.0f} {s['cv_combined']:<7.3f} {s['skew_combined']:<7.2f}"
            )
    print("-" * 70)

    # =========================================================================
    # Generate samples for each condition
    # =========================================================================
    print(f"\nGenerating {N_SAMPLES} samples per condition...")

    samples_per_condition = N_SAMPLES // (n_contrasts * n_sat)
    samples_by_condition = defaultdict(dict)

    for contrast in contrast_knots:
        for sat_level in range(n_sat):
            params = cond_params.get_params(sat_level, contrast)
            correct_direction = rng.uniform(
                -1.0, 1.0, size=samples_per_condition
            ).astype(np.float32)

            responses, rts_timesteps, rts_seconds = sample_response_and_rt_conditioned(
                samples_per_condition, params, DT, TAU_OFFSET, rng
            )

            x_T, x_RT, rts_clamped = ancestral_sample_targets_binary(
                responses, rts_timesteps, alpha_bars, R_S, correct_direction, rng
            )

            samples_by_condition[contrast][sat_level] = {
                "x_T": x_T,
                "responses": responses,
                "rts_seconds": rts_seconds,
                "rts_clamped": rts_clamped,
                "correct_direction": correct_direction,
            }

    print(
        f"  Generated {samples_per_condition} samples × {n_contrasts} contrasts × {n_sat} SAT levels"
    )

    # =========================================================================
    # Generate example trajectory
    # =========================================================================
    print("\nGenerating example trajectory...")

    # Use medium SAT, high contrast for the example
    example_sat = n_sat // 2
    example_contrast = contrast_knots[-1]
    example_params = cond_params.get_params(example_sat, example_contrast)

    # Sample a single trial
    example_response, example_rt_ts, example_rt_sec = (
        sample_response_and_rt_conditioned(1, example_params, DT, TAU_OFFSET, rng)
    )
    example_correct_dir = rng.uniform(-1.0, 1.0, size=1).astype(np.float32)

    example_x_T, _, example_rt_clamped = ancestral_sample_targets_binary(
        example_response, example_rt_ts, alpha_bars, R_S, example_correct_dir, rng
    )

    # Generate forward noising trajectory (which we'll display as if it were denoising)
    example_traj = forward_noise_trajectory_binary(example_x_T, alpha_bars, rng)
    example_traj = example_traj[:, 0]  # Shape (T+1,)

    print(
        f"  SAT level: {cond_params.sat_names[example_sat]}, |contrast|={example_contrast}"
    )
    print(f"  Response: {'Correct' if example_response[0] == 1 else 'Error'}")
    print(f"  RT: {example_rt_sec[0]*1000:.0f}ms (τ={example_rt_clamped[0]})")
    print(f"  x_T: {example_x_T[0]:.2f}")

    # =========================================================================
    # Create Figure 3 recreation
    # =========================================================================
    print("\nCreating Figure 3 plots...")

    fig = plt.figure(figsize=(20, 16))

    # Layout:
    # Row 1: d' vs RT, RT diff vs SAT
    # Row 2: CV vs SAT, Skewness vs SAT
    # Row 3: x_T histograms (5 subplots, one per SAT)
    # Row 4: Noising schedule, Example trajectory

    gs = fig.add_gridspec(4, 5, height_ratios=[1, 1, 1, 1], hspace=0.35, wspace=0.3)

    # Row 1
    ax_dprime = fig.add_subplot(gs[0, :2])
    ax_rt_diff = fig.add_subplot(gs[0, 2:4])
    ax_legend = fig.add_subplot(gs[0, 4])

    # Row 2
    ax_cv = fig.add_subplot(gs[1, :2])
    ax_skew = fig.add_subplot(gs[1, 2:4])
    ax_stats = fig.add_subplot(gs[1, 4])

    # Row 3: x_T histograms
    ax_hist = [fig.add_subplot(gs[2, i]) for i in range(n_sat)]

    # Row 4
    ax_schedule = fig.add_subplot(gs[3, :2])
    ax_traj = fig.add_subplot(gs[3, 2:4])
    ax_info = fig.add_subplot(gs[3, 4])

    # -------------------------------------------------------------------------
    # Plot 1: d' vs Mean RT
    # -------------------------------------------------------------------------
    plot_dprime_vs_rt(
        ax_dprime,
        stats_by_condition,
        contrast_knots,
        cond_params.sat_names,
        title="(a) d' vs Mean RT",
    )

    # -------------------------------------------------------------------------
    # Plot 2: RT(error) - RT(correct) vs SAT
    # -------------------------------------------------------------------------
    plot_rt_difference_vs_sat(
        ax_rt_diff,
        stats_by_condition,
        contrast_knots,
        cond_params.sat_names,
        title="(b) RT(error) - RT(correct) vs SAT",
    )

    # -------------------------------------------------------------------------
    # Legend panel
    # -------------------------------------------------------------------------
    ax_legend.axis("off")
    ax_legend.set_title("Contrast Levels", fontsize=10)

    colors = get_contrast_colors(n_contrasts)
    for c_idx, contrast in enumerate(contrast_knots):
        ax_legend.plot(
            [],
            [],
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|contrast| = {contrast:.1f}",
        )
    ax_legend.legend(loc="center", fontsize=10)

    # -------------------------------------------------------------------------
    # Plot 3: SD(RT)/Mean(RT) vs SAT
    # -------------------------------------------------------------------------
    plot_cv_vs_sat(
        ax_cv,
        stats_by_condition,
        contrast_knots,
        cond_params.sat_names,
        title="(c) SD(RT)/Mean(RT) vs SAT",
        which="combined",
    )

    # -------------------------------------------------------------------------
    # Plot 4: Skewness(RT) vs SAT
    # -------------------------------------------------------------------------
    plot_skewness_vs_sat(
        ax_skew,
        stats_by_condition,
        contrast_knots,
        cond_params.sat_names,
        title="(d) Skewness(RT) vs SAT",
        which="combined",
    )

    # -------------------------------------------------------------------------
    # Stats panel
    # -------------------------------------------------------------------------
    ax_stats.axis("off")

    # Show U-shape indicators
    stats_text = "U-shape indicators:\n\n"

    for c_idx, contrast in enumerate([contrast_knots[0], contrast_knots[-1]]):
        rt_diffs = [stats_by_condition[contrast][sl]["rt_diff"] for sl in range(n_sat)]
        cvs = [stats_by_condition[contrast][sl]["cv_combined"] for sl in range(n_sat)]
        skews = [
            stats_by_condition[contrast][sl]["skew_combined"] for sl in range(n_sat)
        ]

        # Check for U-shape: minimum in middle
        rt_diff_min_idx = np.argmin(np.abs(rt_diffs))
        cv_min_idx = np.argmin(cvs)
        skew_min_idx = np.argmin(skews)

        stats_text += f"|c|={contrast:.1f}:\n"
        stats_text += f"  RT diff min: {cond_params.sat_names[rt_diff_min_idx][:6]}\n"
        stats_text += f"  CV min: {cond_params.sat_names[cv_min_idx][:6]}\n"
        stats_text += f"  Skew min: {cond_params.sat_names[skew_min_idx][:6]}\n\n"

    ax_stats.text(
        0.1,
        0.9,
        stats_text,
        transform=ax_stats.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    # -------------------------------------------------------------------------
    # Plot 5: x_T histograms by SAT level
    # -------------------------------------------------------------------------
    plot_xT_histograms_by_sat(
        ax_hist, samples_by_condition, contrast_knots, cond_params.sat_names, R_S
    )

    # -------------------------------------------------------------------------
    # Plot 6: Noising schedule
    # -------------------------------------------------------------------------
    plot_schedule(
        ax_schedule, betas, alpha_bars, DT, TAU_OFFSET, title="(e) Noising Schedule"
    )

    # -------------------------------------------------------------------------
    # Plot 7: Example trajectory
    # -------------------------------------------------------------------------
    plot_example_trajectory(
        ax_traj,
        example_traj,
        R_S,
        example_rt_clamped[0],
        DT,
        title=f"(f) Example Trajectory ({cond_params.sat_names[example_sat]}, |c|={example_contrast})",
    )

    # -------------------------------------------------------------------------
    # Info panel
    # -------------------------------------------------------------------------
    ax_info.axis("off")

    info_text = f"""Configuration:
    
Diffusion:
  T = {T} steps
  dt = {DT*1000:.1f} ms/step
  τ_offset = {TAU_OFFSET}
  
Geometry:
  R_s = ±{R_S}
  
SAT levels: {n_sat}
Contrasts: {list(contrast_knots)}

Samples: {N_SAMPLES} total
  ({samples_per_condition} per condition)
"""

    ax_info.text(
        0.1,
        0.9,
        info_text,
        transform=ax_info.transAxes,
        fontsize=9,
        verticalalignment="top",
        fontfamily="monospace",
        bbox=dict(boxstyle="round", facecolor="lightblue", alpha=0.5),
    )

    # =========================================================================
    # Finalize
    # =========================================================================
    fig.suptitle(
        "Rafiei & Rahnev (2021) Figure 3 Recreation: Target Distributions",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.savefig("demo_binary_figure.png", dpi=150, bbox_inches="tight")
    print(f"\nSaved figure to demo_binary_figure.png")
    plt.show()

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\nKey observations from target distributions:")

    # RT difference pattern
    print("\n1. RT(error) - RT(correct):")
    for contrast in [contrast_knots[0], contrast_knots[-1]]:
        print(f"   |c|={contrast:.1f}: ", end="")
        for sl in range(n_sat):
            diff = stats_by_condition[contrast][sl]["rt_diff"]
            print(f"{diff:+.0f}", end=" → " if sl < n_sat - 1 else "")
        print(" ms")

    # CV pattern
    print("\n2. SD(RT)/Mean(RT):")
    for contrast in [contrast_knots[0], contrast_knots[-1]]:
        print(f"   |c|={contrast:.1f}: ", end="")
        for sl in range(n_sat):
            cv = stats_by_condition[contrast][sl]["cv_combined"]
            print(f"{cv:.3f}", end=" → " if sl < n_sat - 1 else "")
        print()

    # Skewness pattern
    print("\n3. Skewness(RT):")
    for contrast in [contrast_knots[0], contrast_knots[-1]]:
        print(f"   |c|={contrast:.1f}: ", end="")
        for sl in range(n_sat):
            skew = stats_by_condition[contrast][sl]["skew_combined"]
            print(f"{skew:.2f}", end=" → " if sl < n_sat - 1 else "")
        print()

    print("\nNote: These are TARGET distributions that a diffusion model would learn.")
    print(
        "The U-shaped curves should emerge if the config parameters are set correctly."
    )


if __name__ == "__main__":
    main()
