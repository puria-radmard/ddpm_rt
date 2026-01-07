"""
Test script for diffusion-based reaction time model (Binary 2AFC).

Loads trained model and evaluates on all combinations of:
- Polarity (correct_direction): -1 and +1
- Contrast levels: all knots from config
- SAT levels: all 5 levels

Reproduces Figure 3 from Rafiei & Rahnev (2021):
1. d' vs Mean RT
2. RT(error) - RT(correct) vs SAT
3. SD(RT)/Mean(RT) vs SAT  
4. Skewness(RT) vs SAT

Target distributions shown as dotted lines, empirical as solid.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import norm, skew
from collections import defaultdict

from utils.circular import (
    load_config,
    create_noising_schedule,
    create_noising_schedule_torch,
)

from utils.binary import (
    ConditionParameters,
    accuracy_to_dprime,
    denoise_trajectory_binary,
    compute_empirical_rt_binary,
    compute_empirical_response_binary,
    NoisePredictorBinary,
)


def get_contrast_colors(n_contrasts: int, cmap: str = "plasma"):
    """Get colors for different contrast levels."""
    return plt.cm.get_cmap(cmap)(np.linspace(0.2, 0.9, n_contrasts))


def compute_empirical_stats(
    rts_correct_ms: np.ndarray, rts_error_ms: np.ndarray, n_correct: int, n_error: int
) -> dict:
    """
    Compute empirical statistics from RT distributions.

    Uses histogram-based measurements for SD and skewness (no gamma fitting).
    """
    n_total = n_correct + n_error

    if n_total == 0:
        return {
            "p_correct": np.nan,
            "dprime": np.nan,
            "rt_correct_mean": np.nan,
            "rt_error_mean": np.nan,
            "rt_diff": np.nan,
            "rt_combined_mean": np.nan,
            "cv_correct": np.nan,
            "cv_error": np.nan,
            "cv_combined": np.nan,
            "skew_correct": np.nan,
            "skew_error": np.nan,
            "skew_combined": np.nan,
        }

    p_correct = n_correct / n_total
    dprime = (
        accuracy_to_dprime(np.array([p_correct]))[0] if 0 < p_correct < 1 else np.nan
    )

    # Mean RTs
    rt_c_mean = np.mean(rts_correct_ms) if len(rts_correct_ms) > 0 else np.nan
    rt_e_mean = np.mean(rts_error_ms) if len(rts_error_ms) > 0 else np.nan
    rt_diff = (
        rt_e_mean - rt_c_mean
        if not (np.isnan(rt_c_mean) or np.isnan(rt_e_mean))
        else np.nan
    )

    # Combined RTs
    all_rts = (
        np.concatenate([rts_correct_ms, rts_error_ms])
        if len(rts_correct_ms) > 0 or len(rts_error_ms) > 0
        else np.array([])
    )
    rt_combined_mean = np.mean(all_rts) if len(all_rts) > 0 else np.nan

    # CV (SD/mean) - empirical from histogram
    cv_c = (
        np.std(rts_correct_ms) / np.mean(rts_correct_ms)
        if len(rts_correct_ms) > 1
        else np.nan
    )
    cv_e = (
        np.std(rts_error_ms) / np.mean(rts_error_ms)
        if len(rts_error_ms) > 1
        else np.nan
    )
    cv_combined = np.std(all_rts) / np.mean(all_rts) if len(all_rts) > 1 else np.nan

    # Skewness - empirical from histogram (scipy.stats.skew)
    skew_c = skew(rts_correct_ms) if len(rts_correct_ms) > 2 else np.nan
    skew_e = skew(rts_error_ms) if len(rts_error_ms) > 2 else np.nan
    skew_combined = skew(all_rts) if len(all_rts) > 2 else np.nan

    return {
        "p_correct": p_correct,
        "dprime": dprime,
        "rt_correct_mean": rt_c_mean,
        "rt_error_mean": rt_e_mean,
        "rt_diff": rt_diff,
        "rt_combined_mean": rt_combined_mean,
        "cv_correct": cv_c,
        "cv_error": cv_e,
        "cv_combined": cv_combined,
        "skew_correct": skew_c,
        "skew_error": skew_e,
        "skew_combined": skew_combined,
    }


def main():
    # =========================================================================
    # Load configuration and model
    # =========================================================================
    config = load_config("config_binary.yaml")

    T = config["diffusion"]["T"]
    BETA_TIME_KNOTS = config["diffusion"]["beta_time_knots"]
    BETA_VALS = config["diffusion"]["beta_vals"]
    DT = config["time"]["dt"]
    TAU_OFFSET = config["time"]["tau_offset"]
    R_S = config["geometry"]["R_s"]

    TIME_EMBED_DIM = config["network"]["time_embed_dim"]
    SAT_EMBED_DIM = config["network"]["sat_embed_dim"]
    HIDDEN_DIMS = config["network"]["hidden_dims"]
    ACTIVATION = config["network"]["activation"]

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model
    output_dir = Path("training_outputs_binary")
    model_path = output_dir / "model.pt"

    if not model_path.exists():
        print(f"Error: No model found at {model_path}")
        print("Please run train_binary.py first.")
        return

    cond_params = ConditionParameters(config)
    n_sat = cond_params.n_sat_levels
    contrast_knots = cond_params.contrast_knots
    n_contrasts = len(contrast_knots)

    print("=" * 70)
    print("DIFFUSION RT MODEL (BINARY 2AFC) - TEST")
    print("Reproducing Rafiei & Rahnev (2021) Figure 3")
    print("=" * 70)

    # Create model and load weights
    model = NoisePredictorBinary(
        time_embed_dim=TIME_EMBED_DIM,
        sat_embed_dim=SAT_EMBED_DIM,
        n_sat_levels=n_sat,
        hidden_dims=HIDDEN_DIMS,
        activation_type=ACTIVATION,
    ).to(device)

    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    step = checkpoint.get("step", "unknown")
    print(f"\nLoaded model from step {step}")
    print(f"SAT levels: {n_sat} ({', '.join(cond_params.sat_names)})")
    print(f"Contrast knots: {contrast_knots}")

    # Noising schedule
    betas_np, alpha_bars_np = create_noising_schedule(T, BETA_TIME_KNOTS, BETA_VALS)
    betas_torch, alpha_bars_torch = create_noising_schedule_torch(
        T, BETA_TIME_KNOTS, BETA_VALS, device
    )

    # =========================================================================
    # Generate samples for all conditions
    # =========================================================================
    print("\nGenerating samples for all conditions...")

    # Samples per condition (polarity × contrast × SAT)
    SAMPLES_PER_CONDITION = 2048
    polarities = [-1.0, 1.0]

    # Storage for empirical stats
    empirical_stats = defaultdict(dict)  # [contrast][sat_level] -> stats

    for contrast in contrast_knots:
        for sat_level in range(n_sat):
            all_rts_correct_ms = []
            all_rts_error_ms = []
            n_correct_total = 0
            n_error_total = 0

            for polarity in polarities:
                # Create batch
                sat_arr = np.full(SAMPLES_PER_CONDITION, sat_level, dtype=np.int64)
                contrast_arr = np.full(
                    SAMPLES_PER_CONDITION, contrast, dtype=np.float32
                )
                correct_dir_arr = np.full(
                    SAMPLES_PER_CONDITION, polarity, dtype=np.float32
                )

                sat_t = torch.tensor(sat_arr, dtype=torch.long, device=device)
                contrast_t = torch.tensor(
                    contrast_arr, dtype=torch.float32, device=device
                )
                correct_dir_t = torch.tensor(
                    correct_dir_arr, dtype=torch.float32, device=device
                )

                # Generate trajectories
                with torch.no_grad():
                    traj, x_T, _ = denoise_trajectory_binary(
                        model,
                        correct_dir_t,
                        sat_t,
                        contrast_t,
                        alpha_bars_torch,
                        betas_torch,
                        T,
                        SAMPLES_PER_CONDITION,
                        device,
                    )

                traj_np = traj.cpu().numpy()

                # Compute empirical RT and response
                rts = compute_empirical_rt_binary(traj_np, R_S)
                responses = compute_empirical_response_binary(
                    traj_np, R_S, correct_dir_arr
                )

                # Convert RTs to ms (only for crossed samples)
                crossed = rts >= 0
                rts_sec = np.where(crossed, (rts - TAU_OFFSET) * DT, np.nan)
                rts_ms = rts_sec * 1000

                # Collect RTs by response type
                for i in range(SAMPLES_PER_CONDITION):
                    if crossed[i] and not np.isnan(responses[i]):
                        if responses[i] == 1:
                            all_rts_correct_ms.append(rts_ms[i])
                            n_correct_total += 1
                        else:
                            all_rts_error_ms.append(rts_ms[i])
                            n_error_total += 1

            # Compute empirical stats for this condition
            rts_correct = np.array(all_rts_correct_ms)
            rts_error = np.array(all_rts_error_ms)

            stats = compute_empirical_stats(
                rts_correct, rts_error, n_correct_total, n_error_total
            )
            empirical_stats[contrast][sat_level] = stats

            print(
                f"  |c|={contrast:.1f}, SAT={cond_params.sat_names[sat_level][:8]}: "
                f"acc={stats['p_correct']:.2f}, RT_c={stats['rt_correct_mean']:.0f}ms, "
                f"RT_e={stats['rt_error_mean']:.0f}ms, n={n_correct_total + n_error_total}"
            )

    # =========================================================================
    # Compute target (analytical) stats
    # =========================================================================
    print("\nComputing target statistics...")

    target_stats = defaultdict(dict)
    for contrast in contrast_knots:
        for sat_level in range(n_sat):
            target_stats[contrast][sat_level] = cond_params.get_analytical_stats(
                sat_level, contrast
            )

    # =========================================================================
    # Create Figure 3 recreation
    # =========================================================================
    print("\nCreating comparison plots...")

    fig = plt.figure(figsize=(16, 12))

    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

    ax_dprime = fig.add_subplot(gs[0, 0])
    ax_rt_diff = fig.add_subplot(gs[0, 1])
    ax_cv = fig.add_subplot(gs[1, 0])
    ax_skew = fig.add_subplot(gs[1, 1])

    colors = get_contrast_colors(n_contrasts)
    x = np.arange(n_sat)

    # -------------------------------------------------------------------------
    # (a) d' vs Mean RT
    # -------------------------------------------------------------------------
    ax = ax_dprime

    for c_idx, contrast in enumerate(contrast_knots):
        # Target (dotted)
        dprimes_target = [target_stats[contrast][sl]["dprime"] for sl in range(n_sat)]
        mean_rts_target = [
            target_stats[contrast][sl]["rt_combined_mean"] for sl in range(n_sat)
        ]
        ax.plot(
            mean_rts_target,
            dprimes_target,
            "o--",
            color=colors[c_idx],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

        # Empirical (solid)
        dprimes_emp = [empirical_stats[contrast][sl]["dprime"] for sl in range(n_sat)]
        mean_rts_emp = [
            empirical_stats[contrast][sl]["rt_combined_mean"] for sl in range(n_sat)
        ]
        ax.plot(
            mean_rts_emp,
            dprimes_emp,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("Mean RT (ms)")
    ax.set_ylabel("d'")
    ax.set_title("(a) d' vs Mean RT")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Add annotation for target vs empirical
    ax.plot([], [], "k--", linewidth=2, alpha=0.7, label="Target")
    ax.plot([], [], "k-", linewidth=2, label="Empirical")

    # -------------------------------------------------------------------------
    # (b) RT(error) - RT(correct) vs SAT
    # -------------------------------------------------------------------------
    ax = ax_rt_diff

    for c_idx, contrast in enumerate(contrast_knots):
        # Target (dotted)
        rt_diffs_target = [target_stats[contrast][sl]["rt_diff"] for sl in range(n_sat)]
        ax.plot(
            x,
            rt_diffs_target,
            "o--",
            color=colors[c_idx],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

        # Empirical (solid)
        rt_diffs_emp = [empirical_stats[contrast][sl]["rt_diff"] for sl in range(n_sat)]
        ax.plot(
            x,
            rt_diffs_emp,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xlabel("SAT Level")
    ax.set_ylabel("RT(error) - RT(correct) (ms)")
    ax.set_title("(b) RT(error) - RT(correct) vs SAT")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [name[:6] for name in cond_params.sat_names], rotation=45, ha="right"
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # (c) SD(RT)/Mean(RT) vs SAT
    # -------------------------------------------------------------------------
    ax = ax_cv

    for c_idx, contrast in enumerate(contrast_knots):
        # Target (dotted)
        cvs_target = [target_stats[contrast][sl]["cv_combined"] for sl in range(n_sat)]
        ax.plot(
            x,
            cvs_target,
            "o--",
            color=colors[c_idx],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

        # Empirical (solid)
        cvs_emp = [empirical_stats[contrast][sl]["cv_combined"] for sl in range(n_sat)]
        ax.plot(
            x,
            cvs_emp,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("SAT Level")
    ax.set_ylabel("SD(RT) / Mean(RT)")
    ax.set_title("(c) SD(RT)/Mean(RT) vs SAT")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [name[:6] for name in cond_params.sat_names], rotation=45, ha="right"
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # (d) Skewness(RT) vs SAT
    # -------------------------------------------------------------------------
    ax = ax_skew

    for c_idx, contrast in enumerate(contrast_knots):
        # Target (dotted)
        skews_target = [
            target_stats[contrast][sl]["skew_combined"] for sl in range(n_sat)
        ]
        ax.plot(
            x,
            skews_target,
            "o--",
            color=colors[c_idx],
            linewidth=2,
            markersize=6,
            alpha=0.7,
        )

        # Empirical (solid)
        skews_emp = [
            empirical_stats[contrast][sl]["skew_combined"] for sl in range(n_sat)
        ]
        ax.plot(
            x,
            skews_emp,
            "o-",
            color=colors[c_idx],
            linewidth=2,
            markersize=8,
            label=f"|c|={contrast:.1f}",
        )

    ax.set_xlabel("SAT Level")
    ax.set_ylabel("Skewness(RT)")
    ax.set_title("(d) Skewness(RT) vs SAT")
    ax.set_xticks(x)
    ax.set_xticklabels(
        [name[:6] for name in cond_params.sat_names], rotation=45, ha="right"
    )
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.3)

    # -------------------------------------------------------------------------
    # Overall title and legend
    # -------------------------------------------------------------------------
    fig.suptitle(
        f"Figure 3 Recreation: Target (dotted) vs Empirical (solid) | Model step {step}",
        fontsize=14,
        fontweight="bold",
    )

    plt.tight_layout()

    save_path = output_dir / "demo_reprod.png"
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\nSaved figure to {save_path}")
    plt.show()

    # =========================================================================
    # Summary statistics
    # =========================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\nAccuracy comparison (target → empirical):")
    for sat_level in range(n_sat):
        print(f"\n  {cond_params.sat_names[sat_level]}:")
        for contrast in contrast_knots:
            t_acc = target_stats[contrast][sat_level]["p_correct"]
            e_acc = empirical_stats[contrast][sat_level]["p_correct"]
            print(f"    |c|={contrast:.1f}: {t_acc:.2f} → {e_acc:.2f}")

    print("\nRT difference comparison (target → empirical):")
    for sat_level in range(n_sat):
        print(f"\n  {cond_params.sat_names[sat_level]}:")
        for contrast in contrast_knots:
            t_diff = target_stats[contrast][sat_level]["rt_diff"]
            e_diff = empirical_stats[contrast][sat_level]["rt_diff"]
            print(f"    |c|={contrast:.1f}: {t_diff:+.0f}ms → {e_diff:+.0f}ms")


if __name__ == "__main__":
    main()
