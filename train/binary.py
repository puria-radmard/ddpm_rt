"""
Training script for diffusion-based reaction time model (Binary 2AFC).

Trains a noise prediction network with:
- SAT condition embedding (5 levels)
- Symmetric contrast-dependent parameters
- Continuous correct_direction in [-1, +1]

Visualization shows:
1. Target vs generated x_T distributions
2. Target vs generated trajectories
3. Loss by timestep (magma colormap)
4. Average loss curve
"""

import numpy as np
import torch
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

# Shared utilities
from utils.circular import (
    load_config,
    create_noising_schedule,
    create_noising_schedule_torch,
)

# Binary-specific utilities
from utils.binary import (
    ConditionParameters,
    sample_response_and_rt_conditioned,
    ancestral_sample_targets_binary,
    forward_noise_trajectory_binary,
    prepare_training_batch_all_timesteps_binary,
    generate_training_batch_binary,
    denoise_trajectory_binary,
    compute_empirical_rt_binary,
    compute_empirical_response_binary,
    NoisePredictorBinary,
)


def train_step(
    model: NoisePredictorBinary,
    optimizer: optim.Optimizer,
    x_T: torch.Tensor,
    correct_dir: torch.Tensor,
    sat_levels: torch.Tensor,
    contrasts: torch.Tensor,
    alpha_bars: torch.Tensor,
    T: int,
) -> tuple:
    """Perform a single training step."""
    model.train()
    optimizer.zero_grad()

    x_tau, noise, tau = prepare_training_batch_all_timesteps_binary(x_T, alpha_bars, T)
    eps_pred = model(x_tau, correct_dir, sat_levels, contrasts, tau)

    mse_per_sample_tau = (eps_pred - noise) ** 2
    losses_by_tau = mse_per_sample_tau.mean(dim=0)
    loss_total = losses_by_tau.mean()

    loss_total.backward()
    optimizer.step()

    return loss_total.item(), losses_by_tau.detach().cpu().numpy()


def generate_visualization(
    model: NoisePredictorBinary,
    config: dict,
    cond_params: ConditionParameters,
    alpha_bars_np: np.ndarray,
    alpha_bars_torch: torch.Tensor,
    betas_torch: torch.Tensor,
    step: int,
    loss_history: dict,
    output_dir: Path,
    device: str,
):
    """
    Generate visualization comparing target and generated samples.

    Uses randomly generated conditions for each visualization.
    """
    T = config["diffusion"]["T"]
    DT = config["time"]["dt"]
    TAU_OFFSET = config["time"]["tau_offset"]
    R_S = config["geometry"]["R_s"]
    NUM_TRAJ = config["training"]["num_trajectories"]

    # Use smaller batch for visualization (faster)
    VIS_BATCH = 512

    rng = np.random.default_rng()

    # -------------------------------------------------------------------------
    # Generate random conditions for this visualization
    # -------------------------------------------------------------------------
    sat_levels_np = rng.integers(0, cond_params.n_sat_levels, size=VIS_BATCH)
    contrasts_np = rng.uniform(-1.0, 1.0, size=VIS_BATCH).astype(np.float32)
    correct_dir_np = rng.uniform(-1.0, 1.0, size=VIS_BATCH).astype(np.float32)

    # -------------------------------------------------------------------------
    # Generate TARGET samples
    # -------------------------------------------------------------------------
    params = cond_params.get_params_batch(sat_levels_np, contrasts_np)

    responses_target, rts_ts_target, rts_sec_target = (
        sample_response_and_rt_conditioned(VIS_BATCH, params, DT, TAU_OFFSET, rng)
    )

    x_T_target, _, rts_clamped_target = ancestral_sample_targets_binary(
        responses_target, rts_ts_target, alpha_bars_np, R_S, correct_dir_np, rng
    )

    # Target trajectories (forward noising, displayed as if denoising)
    traj_idx = rng.choice(VIS_BATCH, NUM_TRAJ, replace=False)
    traj_target = forward_noise_trajectory_binary(
        x_T_target[traj_idx], alpha_bars_np, rng
    )
    traj_rts_target = rts_clamped_target[traj_idx]

    # -------------------------------------------------------------------------
    # Generate samples FROM MODEL (same conditions)
    # -------------------------------------------------------------------------
    correct_dir_t = torch.tensor(correct_dir_np, dtype=torch.float32, device=device)
    sat_levels_t = torch.tensor(sat_levels_np, dtype=torch.long, device=device)
    contrasts_t = torch.tensor(contrasts_np, dtype=torch.float32, device=device)

    traj_gen_full, x_T_gen, _ = denoise_trajectory_binary(
        model,
        correct_dir_t,
        sat_levels_t,
        contrasts_t,
        alpha_bars_torch,
        betas_torch,
        T,
        VIS_BATCH,
        device,
    )

    traj_gen_np = traj_gen_full.cpu().numpy()
    x_T_gen_np = x_T_gen.cpu().numpy()

    # Compute empirical RT and response for generated samples
    rts_gen = compute_empirical_rt_binary(traj_gen_np, R_S)
    responses_gen = compute_empirical_response_binary(traj_gen_np, R_S, correct_dir_np)

    # Generated trajectories (subset)
    traj_gen_subset = traj_gen_np[:, traj_idx]
    rts_gen_subset = rts_gen[traj_idx]

    # -------------------------------------------------------------------------
    # Create figure: 2x3 layout
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # -------------------------------------------------------------------------
    # (0,0) Target x_T distribution
    # -------------------------------------------------------------------------
    ax = axes[0, 0]
    x_range = max(np.abs(x_T_target).max() * 1.1, R_S * 2.5)
    bins = np.linspace(-x_range, x_range, 80)

    x_correct = x_T_target[responses_target == 1]
    x_error = x_T_target[responses_target == 0]

    ax.hist(
        x_correct,
        bins=bins,
        alpha=0.6,
        color="green",
        density=True,
        label=f"Correct (n={len(x_correct)})",
    )
    ax.hist(
        x_error,
        bins=bins,
        alpha=0.6,
        color="red",
        density=True,
        label=f"Error (n={len(x_error)})",
    )
    ax.axvline(R_S, color="black", linestyle="--", linewidth=2)
    ax.axvline(-R_S, color="black", linestyle="--", linewidth=2)
    ax.set_xlabel("$x_T$")
    ax.set_ylabel("Density")
    ax.set_title("Target $x_T$ distribution")
    ax.legend(fontsize=8)

    # -------------------------------------------------------------------------
    # (0,1) Generated x_T distribution
    # -------------------------------------------------------------------------
    ax = axes[0, 1]

    valid_gen = ~np.isnan(responses_gen)
    x_correct_gen = x_T_gen_np[valid_gen & (responses_gen == 1)]
    x_error_gen = x_T_gen_np[valid_gen & (responses_gen == 0)]

    if len(x_correct_gen) > 0:
        ax.hist(
            x_correct_gen,
            bins=bins,
            alpha=0.6,
            color="green",
            density=True,
            label=f"Correct (n={len(x_correct_gen)})",
        )
    if len(x_error_gen) > 0:
        ax.hist(
            x_error_gen,
            bins=bins,
            alpha=0.6,
            color="red",
            density=True,
            label=f"Error (n={len(x_error_gen)})",
        )
    ax.axvline(R_S, color="black", linestyle="--", linewidth=2)
    ax.axvline(-R_S, color="black", linestyle="--", linewidth=2)
    ax.set_xlabel("$x_T$")
    ax.set_ylabel("Density")

    n_crossed = (rts_gen >= 0).sum()
    cross_rate = n_crossed / VIS_BATCH * 100
    ax.set_title(f"Generated $x_T$ (crossing: {cross_rate:.1f}%)")
    ax.legend(fontsize=8)

    # -------------------------------------------------------------------------
    # (0,2) Loss by timestep (magma colormap)
    # -------------------------------------------------------------------------
    ax = axes[0, 2]

    valid_mask = ~np.isnan(loss_history["avg"])
    if valid_mask.sum() > 1:
        valid_steps = loss_history["steps"][valid_mask]
        valid_by_tau = loss_history["by_tau"][valid_mask]

        # Color each timestep with magma
        colors = plt.cm.magma(np.linspace(0.1, 0.9, T))

        for tau_idx in range(T):
            ax.plot(
                valid_steps,
                valid_by_tau[:, tau_idx],
                color=colors[tau_idx],
                alpha=0.6,
                linewidth=0.8,
            )

        ax.set_xlabel("Training step")
        ax.set_ylabel("MSE Loss")
        ax.set_title("Loss by timestep")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

        # Colorbar
        sm = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(0, T - 1))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax)
        cbar.set_label("τ (timestep)")
    else:
        ax.text(
            0.5,
            0.5,
            "Not enough data",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Loss by timestep")

    # -------------------------------------------------------------------------
    # (1,0) Target trajectories
    # -------------------------------------------------------------------------
    ax = axes[1, 0]

    colors = plt.cm.magma(np.linspace(0.2, 0.9, NUM_TRAJ))

    for i in range(NUM_TRAJ):
        traj = traj_target[:, i]
        rt = traj_rts_target[i]
        color = colors[i]

        for tau in range(T):
            if rt >= 0 and tau >= rt:
                ls, alpha, lw = "-", 0.9, 1.5
            else:
                ls, alpha, lw = ":", 0.4, 1.0
            ax.plot(
                [tau, tau + 1],
                [traj[tau], traj[tau + 1]],
                color=color,
                linestyle=ls,
                alpha=alpha,
                linewidth=lw,
            )

        if rt >= 0:
            ax.scatter(
                [rt], [traj[rt]], color=color, marker="x", s=50, linewidths=2, zorder=5
            )

    ax.axhline(R_S, color="black", linestyle="--", linewidth=2)
    ax.axhline(-R_S, color="black", linestyle="--", linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xlabel("τ (timestep)")
    ax.set_ylabel("x")
    ax.set_title(f"Target trajectories (n={NUM_TRAJ})")
    ax.set_xlim(0, T)
    y_max = max(np.abs(traj_target).max() * 1.1, R_S * 1.5)
    ax.set_ylim(-y_max, y_max)

    # -------------------------------------------------------------------------
    # (1,1) Generated trajectories
    # -------------------------------------------------------------------------
    ax = axes[1, 1]

    for i in range(NUM_TRAJ):
        traj = traj_gen_subset[:, i]
        rt = rts_gen_subset[i]
        color = colors[i]

        for tau in range(T):
            if rt >= 0 and tau >= rt:
                ls, alpha, lw = "-", 0.9, 1.5
            else:
                ls, alpha, lw = ":", 0.4, 1.0
            ax.plot(
                [tau, tau + 1],
                [traj[tau], traj[tau + 1]],
                color=color,
                linestyle=ls,
                alpha=alpha,
                linewidth=lw,
            )

        if rt >= 0:
            ax.scatter(
                [rt], [traj[rt]], color=color, marker="x", s=50, linewidths=2, zorder=5
            )

    ax.axhline(R_S, color="black", linestyle="--", linewidth=2)
    ax.axhline(-R_S, color="black", linestyle="--", linewidth=2)
    ax.axhline(0, color="gray", linestyle=":", linewidth=1, alpha=0.5)
    ax.set_xlabel("τ (timestep)")
    ax.set_ylabel("x")
    ax.set_title(f"Generated trajectories (n={NUM_TRAJ})")
    ax.set_xlim(0, T)
    ax.set_ylim(-y_max, y_max)

    # -------------------------------------------------------------------------
    # (1,2) Average loss curve
    # -------------------------------------------------------------------------
    ax = axes[1, 2]

    if valid_mask.sum() > 1:
        valid_avg = loss_history["avg"][valid_mask]
        ax.plot(valid_steps, valid_avg, "b-", linewidth=2)
        ax.set_xlabel("Training step")
        ax.set_ylabel("MSE Loss (avg over τ)")
        ax.set_title("Average loss")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
    else:
        ax.text(
            0.5,
            0.5,
            "Not enough data",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title("Average loss")

    # -------------------------------------------------------------------------
    # Finalize
    # -------------------------------------------------------------------------
    fig.suptitle(
        f"Step {step} | Crossing: {cross_rate:.1f}%", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.savefig(output_dir / "log.png", dpi=100, bbox_inches="tight")
    plt.close(fig)

    return cross_rate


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

    TIME_EMBED_DIM = config["network"]["time_embed_dim"]
    SAT_EMBED_DIM = config["network"]["sat_embed_dim"]
    HIDDEN_DIMS = config["network"]["hidden_dims"]
    ACTIVATION = config["network"]["activation"]

    BATCH_SIZE = config["training"]["batch_size"]
    NUM_STEPS = config["training"]["num_steps"]
    LR = config["training"]["learning_rate"]
    PLOT_EVERY = config["training"]["plot_every"]

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Output directory
    output_dir = Path("training_outputs_binary")
    output_dir.mkdir(exist_ok=True)

    # Random seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("DIFFUSION RT MODEL (BINARY 2AFC) - TRAINING")
    print("=" * 60)

    # =========================================================================
    # Setup
    # =========================================================================
    print("\nSetting up...")

    cond_params = ConditionParameters(config)
    print(
        f"  SAT levels: {cond_params.n_sat_levels} ({', '.join(cond_params.sat_names)})"
    )
    print(f"  Contrast knots: {cond_params.contrast_knots}")

    betas_np, alpha_bars_np = create_noising_schedule(T, BETA_TIME_KNOTS, BETA_VALS)
    betas_torch, alpha_bars_torch = create_noising_schedule_torch(
        T, BETA_TIME_KNOTS, BETA_VALS, device
    )

    print(f"  T={T}, dt={DT*1000:.1f}ms, R_s=±{R_S}")

    # Model
    model = NoisePredictorBinary(
        time_embed_dim=TIME_EMBED_DIM,
        sat_embed_dim=SAT_EMBED_DIM,
        n_sat_levels=cond_params.n_sat_levels,
        hidden_dims=HIDDEN_DIMS,
        activation_type=ACTIVATION,
    ).to(device)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # Loss history
    loss_history = {
        "steps": np.arange(NUM_STEPS),
        "avg": np.full(NUM_STEPS, np.nan),
        "by_tau": np.full((NUM_STEPS, T), np.nan),
    }

    # =========================================================================
    # Training loop
    # =========================================================================
    print(f"\nTraining for {NUM_STEPS} steps...")

    pbar = tqdm(range(NUM_STEPS), desc="Training")

    for step in pbar:
        # Generate batch with random conditions
        x_T, correct_dir, sat_levels, contrasts, responses, rts_clamped, rts_seconds = (
            generate_training_batch_binary(
                BATCH_SIZE, cond_params, DT, TAU_OFFSET, alpha_bars_np, R_S, rng, device
            )
        )

        # Train step
        loss_total, losses_by_tau = train_step(
            model,
            optimizer,
            x_T,
            correct_dir,
            sat_levels,
            contrasts,
            alpha_bars_torch,
            T,
        )

        pbar.set_postfix({"loss": f"{loss_total:.4f}"})

        loss_history["avg"][step] = loss_total
        loss_history["by_tau"][step] = losses_by_tau

        # Visualization
        if step % PLOT_EVERY == 0 or step == NUM_STEPS - 1:
            cross_rate = generate_visualization(
                model,
                config,
                cond_params,
                alpha_bars_np,
                alpha_bars_torch,
                betas_torch,
                step,
                loss_history,
                output_dir,
                device,
            )

            tqdm.write(
                f"Step {step}: loss={loss_total:.4f}, crossing={cross_rate:.1f}%"
            )

            # Save checkpoint
            torch.save(
                {
                    "step": step,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "loss_history": {k: v[: step + 1] for k, v in loss_history.items()},
                },
                output_dir / "model.pt",
            )

    print("\nTraining complete!")
    print(f"Model saved to {output_dir / 'model.pt'}")


if __name__ == "__main__":
    main()
