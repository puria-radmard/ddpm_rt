"""
Training script for diffusion-based reaction time model.

Trains a noise prediction network using DDPM loss, with periodic visualization
of generated samples compared to target distribution.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm

from utils.circular import (
    load_config,
    create_noising_schedule,
    create_noising_schedule_torch,
    create_error_rt_spline,
    sample_error_and_rt,
    ancestral_sample_targets,
    forward_noise_to_tau,
    forward_noise_trajectory,
    prepare_training_batch_all_timesteps,
    generate_training_batch,
    denoise_trajectory,
    compute_empirical_rt,
    compute_empirical_error,
    NoisePredictor,
)
from plotting.circular import (
    plot_samples_scatter,
    plot_noised_samples_with_ellipse,
    plot_error_histogram,
    plot_rt_histogram,
    plot_2d_histogram,
    plot_schedule,
    plot_trajectories,
    plot_loss_by_timestep,
    plot_loss_averaged,
)

ANGULAR_RANGE = np.pi * 2


def train_step(
    model: NoisePredictor,
    optimizer: optim.Optimizer,
    x_T: torch.Tensor,
    target_dir: torch.Tensor,
    alpha_bars: torch.Tensor,
    T: int,
) -> tuple:
    """
    Perform a single training step.

    Args:
        model: Noise predictor network
        optimizer: Optimizer
        x_T: Target samples, shape (batch_size, 2)
        target_dir: Target direction, shape (batch_size, 2)
        alpha_bars: Noise schedule, shape (T+1,)
        T: Number of timesteps

    Returns:
        loss_total: Scalar total loss
        losses_by_tau: Loss for each timestep, shape (T,)
    """
    model.train()
    optimizer.zero_grad()

    # Prepare batch with all timesteps
    x_tau, noise, tau = prepare_training_batch_all_timesteps(x_T, alpha_bars, T)
    # x_tau: (batch_size, T, 2)
    # noise: (batch_size, T, 2)
    # tau: (T,)

    # Predict noise
    eps_pred = model(x_tau, target_dir, tau)  # (batch_size, T, 2)

    # MSE loss per timestep
    mse_per_sample_tau = ((eps_pred - noise) ** 2).sum(dim=-1)  # (batch_size, T)
    losses_by_tau = mse_per_sample_tau.mean(dim=0)  # (T,)

    # Total loss (average over batch and timesteps)
    loss_total = losses_by_tau.mean()

    # Backward
    loss_total.backward()
    optimizer.step()

    return loss_total.item(), losses_by_tau.detach().cpu().numpy()


def generate_visualization(
    model: "NoisePredictor",
    config: dict,
    alpha_bars_np: np.ndarray,
    alpha_bars_torch: "torch.Tensor",
    betas_torch: "torch.Tensor",
    spline_func,
    step: int,
    loss_history: dict,
    output_dir: Path,
    device: str,
):
    """
    Generate visualization comparing target and generated samples.

    Creates a 4×3 mosaic:
    | Target x_T | Generated x_T | Loss by τ        |
    | Trajectories (target) | Trajectories (gen) | Loss (avg)       |
    | Error hist (overlay)  | RT hist (overlay)  | 2D hist (target) |
    | Schedule              | 2D hist (gen)      | (empty/stats)    |
    """
    T = config["diffusion"]["T"]
    DT = config["time"]["dt"]
    TAU_OFFSET = config["time"]["tau_offset"]
    R_S = config["geometry"]["R_s"]
    SIGMA_ANGULAR = config["error"]["sigma_angular"]
    GAMMA_SHAPE = config["rt"]["gamma_shape"]
    R_ANNULUS_DEG = config["figure_7c"]["R_annulus_deg"]
    BATCH_SIZE = config["training"]["batch_size"]
    NUM_TRAJ = config["training"]["num_trajectories"]

    rng = np.random.default_rng()

    # -------------------------------------------------------------------------
    # Generate target samples (with random theta per sample)
    # -------------------------------------------------------------------------
    theta_true_target = rng.uniform(0, ANGULAR_RANGE)

    errors_target, rts_timesteps_target, rts_sec_target = sample_error_and_rt(
        BATCH_SIZE, SIGMA_ANGULAR, spline_func, GAMMA_SHAPE, DT, TAU_OFFSET, rng
    )
    x_T_target, _, rts_clamped_target = ancestral_sample_targets(
        errors_target, rts_timesteps_target, alpha_bars_np, R_S, theta_true_target, rng
    )

    # Trajectories for target (forward noising)
    traj_idx = rng.choice(BATCH_SIZE, NUM_TRAJ, replace=False)
    traj_target = forward_noise_trajectory(x_T_target[traj_idx], alpha_bars_np, rng)
    traj_rts_target = rts_clamped_target[traj_idx]

    # -------------------------------------------------------------------------
    # Generate samples from model (with random theta per sample)
    # -------------------------------------------------------------------------
    theta_true_gen = theta_true_target * np.ones(BATCH_SIZE)
    target_dir = torch.tensor(
        np.column_stack([np.cos(theta_true_gen), np.sin(theta_true_gen)]),
        dtype=torch.float32,
        device=device,
    )

    traj_gen, x_T_gen, eps_preds_gen = denoise_trajectory(
        model, target_dir, alpha_bars_torch, betas_torch, T, BATCH_SIZE, device
    )

    # Convert to numpy
    traj_gen_np = traj_gen.cpu().numpy()  # (T+1, batch_size, 2)
    x_T_gen_np = x_T_gen.cpu().numpy()  # (batch_size, 2)
    eps_preds_np = eps_preds_gen.cpu().numpy()  # (T, batch_size, 2)

    # Compute empirical RT and error for generated samples (using per-sample theta)
    rts_gen = compute_empirical_rt(traj_gen_np, R_S)  # -1 if never crossed
    errors_gen = compute_empirical_error(traj_gen_np, R_S, theta_true_gen)

    # Convert RTs to seconds for histogram
    rts_sec_gen = np.where(rts_gen >= 0, (rts_gen - TAU_OFFSET) * DT, np.nan)

    # Subset of trajectories for plotting
    traj_gen_subset = traj_gen_np[:, :NUM_TRAJ, :]
    rts_gen_subset = rts_gen[:NUM_TRAJ]

    # -------------------------------------------------------------------------
    # Create figure
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(20, 16))

    mosaic = [
        ["target_xT", "gen_xT", "loss_tau"],
        ["traj_target", "traj_gen", "loss_avg"],
        ["hist_error", "hist_rt", "hist2d_target"],
        ["schedule", "hist2d_gen", "eps"],
    ]
    axes = fig.subplot_mosaic(mosaic)

    vmin, vmax = 0, T

    # -------------------------------------------------------------------------
    # Row 1: Scatter plots and loss by timestep
    # -------------------------------------------------------------------------
    # Target x_T (no arrow since theta varies per sample)
    sc = plot_samples_scatter(
        axes["target_xT"],
        x_T_target,
        rts_clamped_target,
        R_S,
        title=f"Target $x_T$ (random θ)",
        cmap="magma",
        show_threshold=True,
        show_arrow=False,
        vmin=vmin,
        vmax=vmax,
        # xlim=(-20, 20), ylim=(-20, 20)
    )
    if sc:
        plt.colorbar(sc, ax=axes["target_xT"], label="RT (τ)")

    # Generated x_T
    sc = plot_samples_scatter(
        axes["gen_xT"],
        x_T_gen_np,
        rts_gen,
        R_S,
        title=f"Generated $x_T$ (step {step})",
        cmap="magma",
        show_threshold=True,
        show_arrow=False,
        vmin=vmin,
        vmax=vmax,
        # xlim=(-20, 20), ylim=(-20, 20)
    )
    if sc:
        plt.colorbar(sc, ax=axes["gen_xT"], label="RT (τ)")

    # Loss by timestep
    # Get valid (non-nan) portion of loss history
    valid_mask = ~np.isnan(loss_history["avg"])
    if valid_mask.sum() > 0:
        valid_steps = loss_history["steps"][valid_mask]
        valid_by_tau = loss_history["by_tau"][valid_mask]
        valid_avg = loss_history["avg"][valid_mask]

        plot_loss_by_timestep(
            axes["loss_tau"], valid_by_tau, valid_steps, T, DT, title="Loss by timestep"
        )
    else:
        axes["loss_tau"].text(0.5, 0.5, "No data yet", ha="center", va="center")
        axes["loss_tau"].set_title("Loss by timestep")

    # -------------------------------------------------------------------------
    # Row 2: Trajectories and average loss
    # -------------------------------------------------------------------------
    # Target trajectories (no arrow since theta varies per sample)
    plot_trajectories(
        axes["traj_target"],
        traj_target,
        R_S,
        traj_rts_target,
        title="Target trajectories (noising)",
        cmap="magma",
        num_trajectories=NUM_TRAJ,
        theta_true=None,
    )
    # axes['traj_target'].set_xlim(-20, 20)
    # axes['traj_target'].set_ylim(-20, 20)

    # Generated trajectories
    plot_trajectories(
        axes["traj_gen"],
        traj_gen_subset,
        R_S,
        rts_gen_subset,
        title="Generated trajectories (denoising)",
        cmap="magma",
        num_trajectories=NUM_TRAJ,
        theta_true=None,
    )
    # axes['traj_gen'].set_xlim(-20, 20)
    # axes['traj_gen'].set_ylim(-20, 20)

    # Average loss
    if valid_mask.sum() > 0:
        plot_loss_averaged(
            axes["loss_avg"], valid_avg, valid_steps, title="Average loss"
        )
    else:
        axes["loss_avg"].text(0.5, 0.5, "No data yet", ha="center", va="center")
        axes["loss_avg"].set_title("Average loss")

    # -------------------------------------------------------------------------
    # Row 3: Histograms
    # -------------------------------------------------------------------------
    # Error histogram (overlay)
    ax = axes["hist_error"]
    # Target
    errors_deg_target = np.rad2deg(errors_target)
    ax.hist(
        errors_deg_target,
        bins=60,
        density=True,
        alpha=0.5,
        color="seagreen",
        edgecolor="black",
        linewidth=0.5,
        label="Target",
    )
    # Generated (filter NaN)
    valid_gen = ~np.isnan(errors_gen)
    if valid_gen.sum() > 0:
        errors_deg_gen = np.rad2deg(errors_gen[valid_gen])
        ax.hist(
            errors_deg_gen,
            bins=60,
            density=True,
            alpha=0.5,
            color="coral",
            edgecolor="black",
            linewidth=0.5,
            label="Generated",
        )
    ax.set_xlabel("Angular error (deg)")
    ax.set_ylabel("Density")
    ax.set_title("Angular error distribution")
    ax.legend(fontsize=8)

    # RT histogram (overlay)
    ax = axes["hist_rt"]
    rts_ms_target = rts_sec_target * 1000
    ax.hist(
        rts_ms_target,
        bins=60,
        density=True,
        alpha=0.5,
        color="darkorange",
        edgecolor="black",
        linewidth=0.5,
        label="Target",
    )
    # Generated
    valid_gen_rt = ~np.isnan(rts_sec_gen)
    if valid_gen_rt.sum() > 0:
        rts_ms_gen = rts_sec_gen[valid_gen_rt] * 1000
        ax.hist(
            rts_ms_gen,
            bins=60,
            density=True,
            alpha=0.5,
            color="steelblue",
            edgecolor="black",
            linewidth=0.5,
            label="Generated",
        )
    ax.set_xlabel("RT (ms)")
    ax.set_ylabel("Density")
    ax.set_title("RT distribution")
    ax.legend(fontsize=8)

    # 2D histogram - target
    plot_2d_histogram(
        axes["hist2d_target"],
        errors_target,
        rts_sec_target,
        R_ANNULUS_DEG,
        DT,
        title="Target joint dist.",
        cmap="Blues",
        bins=60,
    )

    # -------------------------------------------------------------------------
    # Row 4: Schedule, generated 2D hist, estimated noise
    # -------------------------------------------------------------------------
    betas_np, _ = create_noising_schedule(
        T, config["diffusion"]["beta_time_knots"], config["diffusion"]["beta_vals"]
    )
    plot_schedule(
        axes["schedule"],
        betas_np,
        alpha_bars_np,
        DT,
        rts_clamped_target,
        TAU_OFFSET,
        title="Noising schedule",
    )

    # 2D histogram - generated
    if valid_gen.sum() > 0 and valid_gen_rt.sum() > 0:
        plot_2d_histogram(
            axes["hist2d_gen"],
            errors_gen,
            rts_sec_gen,
            R_ANNULUS_DEG,
            DT,
            title="Generated joint dist.",
            cmap="Oranges",
            bins=60,
        )
    else:
        axes["hist2d_gen"].text(
            0.5, 0.5, "No valid crossings", ha="center", va="center"
        )
        axes["hist2d_gen"].set_title("Generated joint dist.")

    #     # Stats panel
    #     ax = axes['stats']
    #     ax.axis('off')

    n_crossed = (rts_gen >= 0).sum()
    cross_rate = n_crossed / BATCH_SIZE * 100

    #     stats_text = f"""Training Step: {step}

    # Crossing rate: {cross_rate:.1f}%
    # ({n_crossed}/{BATCH_SIZE} samples)

    # Target mean |x_T|: {np.linalg.norm(x_T_target, axis=1).mean():.2f}
    # Gen mean |x_T|: {np.linalg.norm(x_T_gen_np, axis=1).mean():.2f}

    # Target mean RT: {rts_sec_target.mean()*1000:.0f} ms
    # Gen mean RT: {np.nanmean(rts_sec_gen)*1000:.0f} ms

    # Target mean |error|: {np.rad2deg(np.abs(errors_target)).mean():.1f}°
    # Gen mean |error|: {np.rad2deg(np.nanmean(np.abs(errors_gen))):.1f}°"""

    #     ax.text(0.1, 0.9, stats_text, transform=ax.transAxes, fontsize=10,
    #             verticalalignment='top', fontfamily='monospace',
    #             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Epsilon predictions scatter (colored by timestep)
    ax = axes["eps"]
    # eps_preds_np is (T, batch_size, 2)
    T_steps, batch_sz, _ = eps_preds_np.shape
    eps_flat = eps_preds_np.reshape(-1, 2)  # (T * batch_size, 2)
    tau_colors = np.repeat(
        np.arange(T_steps), batch_sz
    )  # [0,0,...,0,1,1,...,1,...,T-1,...]

    sc = ax.scatter(
        eps_flat[:, 0],
        eps_flat[:, 1],
        c=tau_colors,
        cmap="magma",
        vmin=0,
        vmax=T_steps,
        alpha=0.3,
        s=5,
    )
    plt.colorbar(sc, ax=ax, label="τ (timestep)")
    ax.set_xlabel("$\\epsilon_1$")
    ax.set_ylabel("$\\epsilon_2$")
    ax.set_title("Predicted $\\epsilon$ during generation")
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=0.5, alpha=0.5)
    ax.axvline(0, color="gray", linewidth=0.5, alpha=0.5)

    # -------------------------------------------------------------------------
    # Save
    # -------------------------------------------------------------------------
    plt.tight_layout()
    save_path = output_dir / f"log.png"
    plt.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    return cross_rate


def main():
    # =========================================================================
    # Load configuration
    # =========================================================================
    config = load_config("config.yaml")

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

    TIME_EMBED_DIM = config["network"]["time_embed_dim"]
    HIDDEN_DIMS = config["network"]["hidden_dims"]

    BATCH_SIZE = config["training"]["batch_size"]
    NUM_STEPS = config["training"]["num_steps"]
    LR = config["training"]["learning_rate"]
    PLOT_EVERY = config["training"]["plot_every"]

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Output directory
    output_dir = Path("training_outputs")
    output_dir.mkdir(exist_ok=True)

    # Random seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    rng = np.random.default_rng(SEED)

    print("=" * 60)
    print("DIFFUSION RT MODEL - TRAINING")
    print("=" * 60)

    # =========================================================================
    # Setup
    # =========================================================================
    print("\nSetting up...")

    # Noising schedule
    betas_np, alpha_bars_np = create_noising_schedule(T, BETA_TIME_KNOTS, BETA_VALS)
    betas_torch, alpha_bars_torch = create_noising_schedule_torch(
        T, BETA_TIME_KNOTS, BETA_VALS, device
    )

    # Spline
    spline_func, angular_errors_data = create_error_rt_spline(
        EUCLIDEAN_ERRORS_DEG, RTS_MS, R_ANNULUS_DEG
    )

    # Model
    model = NoisePredictor(time_embed_dim=TIME_EMBED_DIM, hidden_dims=HIDDEN_DIMS).to(
        device
    )

    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {num_params:,}")

    # Optimizer
    optimizer = optim.AdamW(model.parameters(), lr=LR)

    # Loss history - pre-allocated numpy arrays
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
        # Generate batch (with random theta_true per sample)
        x_T, target_dir, errors, rts_clamped, theta_true = generate_training_batch(
            BATCH_SIZE,
            SIGMA_ANGULAR,
            spline_func,
            GAMMA_SHAPE,
            DT,
            TAU_OFFSET,
            alpha_bars_np,
            R_S,
            rng,
            device,
            angular_range=ANGULAR_RANGE,
        )

        # Train step
        loss_total, losses_by_tau = train_step(
            model, optimizer, x_T, target_dir, alpha_bars_torch, T
        )

        # Update progress bar
        pbar.set_postfix({"loss": f"{loss_total:.4f}"})

        # Store loss in pre-allocated arrays
        loss_history["avg"][step] = loss_total
        loss_history["by_tau"][step] = losses_by_tau

        # Log periodically
        if step % PLOT_EVERY == 0 or step == NUM_STEPS - 1:

            # Generate visualization
            cross_rate = generate_visualization(
                model,
                config,
                alpha_bars_np,
                alpha_bars_torch,
                betas_torch,
                spline_func,
                step,
                loss_history,
                output_dir,
                device,
            )

            tqdm.write(
                f"Step {step}: loss={loss_total:.4f}, crossing={cross_rate:.1f}%"
            )

            # Save model checkpoint
            model_path = output_dir / "model.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "config": config,
                    "loss_history": {k: v[:step] for k, v in loss_history.items()},
                },
                model_path,
            )

    print("\nTraining complete!")


if __name__ == "__main__":
    main()
