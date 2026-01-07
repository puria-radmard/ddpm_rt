"""
Utility functions for diffusion-based reaction time modeling.

Convention:
- τ = 0: fully noised
- τ = T: clean sample (target)
- Forward noising: x_T → x_0
- Denoising (generation): x_0 → x_T
"""

import numpy as np
from scipy.interpolate import interp1d
import yaml
from pathlib import Path

import torch
import torch.nn as nn
from torch import Tensor as _T


# =============================================================================
# Configuration loading
# =============================================================================


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# =============================================================================
# Noising schedule
# =============================================================================


def create_noising_schedule(T: int, beta_time_knots: list[int], beta_vals: list[float]):
    """
    Create linear noising schedule for diffusion process.

    Forward noising: q(x_τ | x_T) = N(√α̅_τ · x_T, (1 - α̅_τ) · I)

    Args:
        T: Number of diffusion timesteps
        beta_start: β at τ=0
        beta_end: β at τ=T-1

    Returns:
        betas: shape (T,), noise schedule β_τ for τ = 0, ..., T-1
        alpha_bars: shape (T+1,), cumulative α̅_τ for τ = 0, ..., T
            where α̅_T = 1 and α̅_τ = ∏_{s=τ}^{T-1} (1 - β_s)
    """

    assert beta_time_knots == sorted(beta_time_knots)
    assert beta_time_knots[0] == 0
    assert beta_time_knots[-1] == T - 1

    # Interpolate β linearly between knots
    f_beta = interp1d(beta_time_knots, beta_vals, kind="linear")
    betas = f_beta(np.arange(T))

    # Compute α̅_τ from τ=T backwards to τ=0
    alpha_bars = np.ones(T + 1)
    for tau in range(T - 1, -1, -1):
        alpha_bars[tau] = alpha_bars[tau + 1] * (1 - betas[tau])

    return betas, alpha_bars


def create_noising_schedule_torch(
    T: int, beta_time_knots: list[int], beta_vals: list[float], device="cpu"
):
    """Torch version of create_noising_schedule."""
    betas, alpha_bars = create_noising_schedule(T, beta_time_knots, beta_vals)
    return torch.tensor(betas, dtype=torch.float32, device=device), torch.tensor(
        alpha_bars, dtype=torch.float32, device=device
    )


# =============================================================================
# Error-RT spline
# =============================================================================


def create_error_rt_spline(
    euclidean_errors_deg: np.ndarray, rts_ms: np.ndarray, R_annulus_deg: float
):
    """
    Create a linear spline mapping |angular error| → mean RT.

    Converts Euclidean errors from 2D pointing space to angular errors.

    Args:
        euclidean_errors_deg: Euclidean errors in degrees (from Figure 7c)
        rts_ms: Response times in milliseconds
        R_annulus_deg: Radius of stimulus annulus in degrees visual angle

    Returns:
        spline_func: Function mapping |angular_error| (radians) → RT (seconds)
        angular_errors_rad: Converted angular errors (radians) for reference
    """
    # Convert Euclidean error to angular error
    # Tangential component ≈ Euclidean / √2 (isotropic 2D)
    # Angular (rad) = Tangential (deg) / R (deg)
    angular_errors_rad = np.array(euclidean_errors_deg) / (np.sqrt(2) * R_annulus_deg)

    rts_sec = np.array(rts_ms) / 1000.0

    # Linear interpolation with extrapolation clamped to endpoints
    spline_func = interp1d(
        angular_errors_rad,
        rts_sec,
        kind="linear",
        bounds_error=False,
        fill_value=(rts_sec[0], rts_sec[-1]),
    )

    return spline_func, angular_errors_rad


def angular_to_euclidean_error(
    angular_rad: np.ndarray, R_annulus_deg: float
) -> np.ndarray:
    """Convert angular error (radians) to Euclidean error (degrees)."""
    return angular_rad * np.sqrt(2) * R_annulus_deg


def euclidean_to_angular_error(
    euclidean_deg: np.ndarray, R_annulus_deg: float
) -> np.ndarray:
    """Convert Euclidean error (degrees) to angular error (radians)."""
    return np.array(euclidean_deg) / (np.sqrt(2) * R_annulus_deg)


# =============================================================================
# Sampling from target distribution
# =============================================================================


def sample_error_and_rt(
    n_samples: int,
    sigma_angular: float,
    spline_func,
    gamma_shape: float,
    dt: float,
    tau_offset: int = 0,
    rng: np.random.Generator = None,
):
    """
    Sample angular errors and corresponding RTs from joint distribution.

    Error ~ N(0, σ²)
    RT | error ~ Gamma(shape=k, mean=spline(|error|))

    Timestep conversion: τ_RT = RT/dt + tau_offset

    Args:
        n_samples: Number of samples
        sigma_angular: Std of angular error distribution (radians)
        spline_func: Maps |angular_error| → mean RT (seconds)
        gamma_shape: Shape parameter k for Gamma distribution
        dt: Time discretization (seconds per timestep)
        tau_offset: Buffer offset added to RT timesteps
        rng: numpy random generator

    Returns:
        errors: Angular errors in radians, shape (n_samples,)
        rts_timesteps: RTs in diffusion timesteps (with offset), shape (n_samples,)
        rts_seconds: RTs in seconds (without offset), shape (n_samples,)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Sample angular errors from normal distribution
    errors = rng.normal(0, sigma_angular, n_samples)

    # Get mean RT for each error magnitude via spline
    mean_rt_sec = spline_func(np.abs(errors))

    # Sample RT from Gamma(shape=k, scale=mean/k)
    scales = np.maximum(mean_rt_sec / gamma_shape, 1e-6)
    rts_seconds = rng.gamma(shape=gamma_shape, scale=scales)

    # Convert to timesteps with offset
    rts_timesteps = rts_seconds / dt + tau_offset

    return errors, rts_timesteps, rts_seconds


def rt_to_target_radius(rts_timesteps: np.ndarray, alpha_bars: np.ndarray, R_s: float):
    """
    Compute target radius R* given RT timesteps.

    For crossing to occur at timestep τ=RT: √α̅_RT · R* = R_s
    Therefore: R* = R_s / √α̅_RT

    Args:
        rts_timesteps: RT in timesteps, shape (n_samples,)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        R_s: Crossing radius

    Returns:
        R_star: Target radii, shape (n_samples,)
        rts_clamped: Clamped RT values (integers), shape (n_samples,)
    """
    T = len(alpha_bars) - 1

    # Clamp RT to valid range [1, T-1]
    rts_clamped = np.clip(np.round(rts_timesteps), 1, T - 1).astype(int)

    # Get α̅_RT for each sample
    alpha_bar_RT = alpha_bars[rts_clamped]

    # R* = R_s / √α̅_RT
    R_star = R_s / np.sqrt(alpha_bar_RT)

    return R_star, rts_clamped


def ancestral_sample_targets(
    errors: np.ndarray,
    rts_timesteps: np.ndarray,
    alpha_bars: np.ndarray,
    R_s: float,
    theta_true: np.ndarray = None,
    rng: np.random.Generator = None,
):
    """
    Generate target samples x_T using ancestral sampling.

    Given observed (error, RT) at the crossing point, sample the clean target x_T
    from the posterior p(x_T | x_RT).

    p(x_T | x_RT) = N(x_RT / √α̅_RT, (1 - α̅_RT) / α̅_RT · I)

    Args:
        errors: Angular errors at crossing (radians), shape (n_samples,)
        rts_timesteps: RT in timesteps, shape (n_samples,)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        R_s: Crossing radius
        theta_true: True stimulus angle(s) (radians). Can be:
            - None: defaults to 0.0 for all samples
            - float: same angle for all samples
            - np.ndarray of shape (n_samples,): per-sample angles
        rng: numpy random generator

    Returns:
        x_T: Target samples, shape (n_samples, 2)
        x_RT: Crossing points, shape (n_samples, 2)
        rts_clamped: Clamped RT values, shape (n_samples,)
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = len(errors)
    T = len(alpha_bars) - 1

    # Handle theta_true input
    if theta_true is None:
        theta_true = np.zeros(n_samples)
    elif np.isscalar(theta_true):
        theta_true = np.full(n_samples, theta_true)
    else:
        theta_true = np.asarray(theta_true)

    # Clamp RT to valid range
    rts_clamped = np.clip(np.round(rts_timesteps), 1, T - 1).astype(int)

    # Get α̅_RT for each sample
    alpha_bar_RT = alpha_bars[rts_clamped]

    # Crossing point x_RT: radius R_s, angle = theta_true + error
    angles_at_crossing = theta_true + errors
    x_RT = R_s * np.column_stack(
        [np.cos(angles_at_crossing), np.sin(angles_at_crossing)]
    )

    # Sample x_T from posterior p(x_T | x_RT)
    # Mean: x_RT / √α̅_RT
    # Variance: (1 - α̅_RT) / α̅_RT
    mean_xT = x_RT / np.sqrt(alpha_bar_RT[:, None])
    var_xT = (1 - alpha_bar_RT) / alpha_bar_RT
    std_xT = np.sqrt(var_xT)[:, None]

    noise = rng.standard_normal((n_samples, 2))
    x_T = mean_xT + std_xT * noise

    return x_T, x_RT, rts_clamped


# =============================================================================
# Forward noising
# =============================================================================


def forward_noise_to_tau(
    x_T: np.ndarray, tau: int, alpha_bars: np.ndarray, rng: np.random.Generator = None
):
    """
    Apply forward noising to get x_τ from x_T.

    q(x_τ | x_T) = N(√α̅_τ · x_T, (1 - α̅_τ) · I)

    Args:
        x_T: Clean samples, shape (n_samples, 2)
        tau: Target timestep (0 = fully noised, T = clean)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        rng: numpy random generator

    Returns:
        x_tau: Noised samples, shape (n_samples, 2)
        noise: The noise that was added, shape (n_samples, 2)
    """
    if rng is None:
        rng = np.random.default_rng()

    alpha_bar_tau = alpha_bars[tau]
    noise = rng.standard_normal(x_T.shape)
    x_tau = np.sqrt(alpha_bar_tau) * x_T + np.sqrt(1 - alpha_bar_tau) * noise

    return x_tau, noise


def forward_noise_trajectory(
    x_T: np.ndarray, alpha_bars: np.ndarray, rng: np.random.Generator = None
):
    """
    Generate full forward noising trajectory from x_T to x_0.

    Args:
        x_T: Clean samples, shape (n_samples, 2)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        rng: numpy random generator

    Returns:
        trajectory: shape (T+1, n_samples, 2), trajectory[τ] = x_τ
    """
    if rng is None:
        rng = np.random.default_rng()

    T = len(alpha_bars) - 1
    n_samples = x_T.shape[0]

    trajectory = np.zeros((T + 1, n_samples, 2))
    trajectory[T] = x_T

    for tau in range(T - 1, -1, -1):
        trajectory[tau], _ = forward_noise_to_tau(x_T, tau, alpha_bars, rng)

    return trajectory


# =============================================================================
# Torch versions for training
# =============================================================================


def forward_noise_to_tau_torch(
    x_T: _T,
    tau: _T,
    alpha_bars: _T,
):
    """
    Apply forward noising to get x_τ from x_T (batched, torch version).

    Args:
        x_T: Clean samples, shape (batch_size, 2)
        tau: Target timesteps, shape (batch_size,) of integers
        alpha_bars: Cumulative noise schedule, shape (T+1,)

    Returns:
        x_tau: Noised samples, shape (batch_size, 2)
        noise: The noise that was added, shape (batch_size, 2)
    """
    alpha_bar_tau = alpha_bars[tau]  # (batch_size,)
    noise = torch.randn_like(x_T)
    x_tau = (
        torch.sqrt(alpha_bar_tau[:, None]) * x_T
        + torch.sqrt(1 - alpha_bar_tau[:, None]) * noise
    )

    return x_tau, noise


def prepare_training_batch_all_timesteps(
    x_T: _T,
    alpha_bars: _T,
    T: int,
):
    """
    Prepare training batch with all timesteps for parallel computation.

    Args:
        x_T: Clean samples, shape (batch_size, 2)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        T: Number of diffusion timesteps

    Returns:
        x_tau: Noised samples, shape (batch_size, T, 2)
        noise: The noise added, shape (batch_size, T, 2)
        tau: Timestep indices, shape (T,)
    """
    batch_size = x_T.shape[0]
    device = x_T.device

    # Create all timesteps 0, 1, ..., T-1
    tau = torch.arange(T, device=device)  # (T,)

    # Expand x_T for all timesteps: (batch_size, 1, 2) -> broadcast with (T,)
    x_T_expanded = x_T[:, None, :]  # (batch_size, 1, 2)

    # Get alpha_bars for all timesteps (excluding T since α̅_T = 1)
    alpha_bar_tau = alpha_bars[:T]  # (T,)

    # Generate noise for all (batch, timestep) pairs
    noise = torch.randn(batch_size, T, 2, device=device)

    # Compute noised samples: x_τ = √α̅_τ · x_T + √(1-α̅_τ) · ε
    sqrt_alpha_bar = torch.sqrt(alpha_bar_tau)[None, :, None]  # (1, T, 1)
    sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar_tau)[None, :, None]  # (1, T, 1)

    x_tau = sqrt_alpha_bar * x_T_expanded + sqrt_one_minus_alpha_bar * noise

    return x_tau, noise, tau


# =============================================================================
# Sinusoidal time embedding
# =============================================================================


def get_sinusoidal_embedding(timesteps: _T, embed_dim: int) -> _T:
    """
    Create sinusoidal time embeddings.

    Args:
        timesteps: Timestep indices, shape (T,) or (batch_size,)
        embed_dim: Embedding dimension (must be even)

    Returns:
        embeddings: shape (*timesteps.shape, embed_dim)
    """
    assert embed_dim % 2 == 0, "embed_dim must be even"

    half_dim = embed_dim // 2
    emb_scale = np.log(100) / (half_dim - 1)
    emb = torch.exp(
        torch.arange(half_dim, device=timesteps.device, dtype=torch.float32)
        * -emb_scale
    )

    # timesteps can be any shape, we want to compute outer product
    emb = timesteps.float()[:, None] * emb[None, :]  # (*timesteps.shape, half_dim)
    emb = torch.cat(
        [torch.sin(emb), torch.cos(emb)], dim=-1
    )  # (*timesteps.shape, embed_dim)

    return emb


# =============================================================================
# Neural network for noise prediction (requires torch)
# =============================================================================

ACTIVATION_FUNCS = {
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
}


class NoisePredictor(nn.Module):
    """
    MLP that predicts noise ε from noised sample x_τ, timestep τ, and target direction.

    Input: [x (2D), target_direction (2D), time_embedding (16D)] = 20D
    Output: predicted noise ε (2D)
    """

    def __init__(
        self,
        time_embed_dim: int = 16,
        hidden_dims: list = [64, 64],
        activation_type: str = "relu",
    ):
        super().__init__()

        self.activation_type = activation_type
        self.time_embed_dim = time_embed_dim
        input_dim = 2 + 2 + time_embed_dim  # x + target_dir + time_embed

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(ACTIVATION_FUNCS[self.activation_type]())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 2))  # Output: 2D noise

        self.network = nn.Sequential(*layers)

        self.plot_time = True

    def forward(self, x: _T, target_dir: _T, tau: _T) -> _T:
        """
        Forward pass.

        Args:
            x: Noised samples, shape (batch_size, T, 2) or (batch_size, 2)
            target_dir: Target direction on unit circle, shape (batch_size, 2)
            tau: Timestep indices, shape (T,) or (batch_size,)

        Returns:
            Predicted noise, same shape as x
        """
        # Get time embeddings
        time_emb = get_sinusoidal_embedding(
            tau, self.time_embed_dim
        )  # (T, embed_dim) or (batch_size, embed_dim)

        if self.plot_time:
            from matplotlib import pyplot as plt

            plt.imshow(time_emb.detach().cpu())
            plt.savefig("asdf")
            self.plot_time = False

        if x.dim() == 3:
            # x is (batch_size, T, 2)
            batch_size, T_steps, _ = x.shape

            # Expand target_dir: (batch_size, 2) -> (batch_size, T, 2)
            target_dir_expanded = target_dir[:, None, :].expand(-1, T_steps, -1)

            # Expand time_emb: (T, embed_dim) -> (batch_size, T, embed_dim)
            time_emb_expanded = time_emb[None, :, :].expand(batch_size, -1, -1)

            # Concatenate: (batch_size, T, 2 + 2 + embed_dim)
            inp = torch.cat([x, target_dir_expanded, time_emb_expanded], dim=-1)

        else:
            # x is (batch_size, 2)
            # time_emb should be (batch_size, embed_dim)
            inp = torch.cat([x, target_dir, time_emb], dim=-1)

        return self.network(inp)


# =============================================================================
# Denoising (generation) - requires torch
# =============================================================================


def denoise_trajectory(
    model,
    target_dir: _T,
    alpha_bars: _T,
    betas: _T,
    T: int,
    batch_size: int,
    device: str = "cpu",
):
    """
    Generate samples by denoising from x_0 ~ N(0, I) to x_T.

    Uses the standard DDPM sampling procedure.

    Args:
        model: Trained noise predictor
        target_dir: Target direction, shape (batch_size, 2)
        alpha_bars: Cumulative noise schedule, shape (T+1,)
        betas: Noise schedule, shape (T,)
        T: Number of timesteps
        batch_size: Number of samples to generate
        device: Device to run on

    Returns:
        trajectory: Full trajectory, shape (T+1, batch_size, 2)
        x_T: Final samples, shape (batch_size, 2)
    """

    model.eval()

    with torch.no_grad():
        # Initialize from N(0, I)
        x = torch.randn(batch_size, 2, device=device)

        trajectory = torch.zeros(T + 1, batch_size, 2, device=device)
        trajectory[0] = x

        eps_preds = torch.zeros(T, batch_size, 2, device=device)

        # Denoise from τ=0 to τ=T-1
        for tau in range(T):
            tau_tensor = torch.tensor([tau], device=device)

            # Predict noise
            eps_pred = model(x[:, None, :], target_dir, tau_tensor)[
                :, 0, :
            ]  # (batch_size, 2)
            eps_preds[tau] = eps_pred

            # DDPM update step
            alpha_bar_t = alpha_bars[tau]
            alpha_bar_t_next = alpha_bars[tau + 1]
            beta_t = betas[tau]

            # Compute x_{τ+1} from x_τ
            # Using the DDPM sampling formula
            alpha_t = 1 - beta_t

            # Predicted x_0
            xT_pred = (x - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(
                alpha_bar_t
            )

            if tau < T - 1:
                # Vanilla DDPM posterior mean
                mean = (
                    torch.sqrt(alpha_bar_t_next) * beta_t * xT_pred
                    + torch.sqrt(alpha_t) * (1 - alpha_bar_t_next) * x
                ) / (1 - alpha_bar_t)

                # Posterior variance (this is correct)
                var = beta_t * (1 - alpha_bar_t_next) / (1 - alpha_bar_t)
                x = mean + torch.sqrt(var) * torch.randn_like(x)
            else:
                x = xT_pred

            trajectory[tau + 1] = x

    return trajectory, trajectory[T], eps_preds


def compute_empirical_rt(trajectory: np.ndarray, R_s: float) -> np.ndarray:
    """
    Compute empirical RT from denoised trajectories.

    RT = first timestep where radius exceeds R_s (or -1 if never)

    Args:
        trajectory: shape (T+1, n_samples, 2)
        R_s: Crossing radius

    Returns:
        rts: shape (n_samples,), RT in timesteps (-1 if never crossed)
    """
    T_plus_1, n_samples, _ = trajectory.shape
    radii = np.linalg.norm(trajectory, axis=2)  # (T+1, n_samples)

    rts = np.full(n_samples, -1, dtype=int)
    for i in range(n_samples):
        crossings = np.where(radii[:, i] >= R_s)[0]
        if len(crossings) > 0:
            rts[i] = crossings[0]

    return rts


def compute_empirical_error(
    trajectory: np.ndarray, R_s: float, theta_true: np.ndarray = None
) -> np.ndarray:
    """
    Compute empirical angular error at the crossing point.

    Args:
        trajectory: shape (T+1, n_samples, 2)
        R_s: Crossing radius
        theta_true: True target angle(s). Can be:
            - None: defaults to 0.0 for all samples
            - float: same angle for all samples
            - np.ndarray of shape (n_samples,): per-sample angles

    Returns:
        errors: shape (n_samples,), angular error in radians (NaN if never crossed)
    """
    T_plus_1, n_samples, _ = trajectory.shape
    rts = compute_empirical_rt(trajectory, R_s)

    # Handle theta_true input
    if theta_true is None:
        theta_true = np.zeros(n_samples)
    elif np.isscalar(theta_true):
        theta_true = np.full(n_samples, theta_true)
    else:
        theta_true = np.asarray(theta_true)

    errors = np.full(n_samples, np.nan)
    for i in range(n_samples):
        if rts[i] >= 0:
            x_cross = trajectory[rts[i], i]
            theta_cross = np.arctan2(x_cross[1], x_cross[0])
            errors[i] = theta_cross - theta_true[i]
            # Wrap to [-π, π]
            while errors[i] > np.pi:
                errors[i] -= 2 * np.pi
            while errors[i] < -np.pi:
                errors[i] += 2 * np.pi

    return errors


# =============================================================================
# Batch generation for training
# =============================================================================


def generate_training_batch(
    batch_size: int,
    sigma_angular: float,
    spline_func,
    gamma_shape: float,
    dt: float,
    tau_offset: int,
    alpha_bars: np.ndarray,
    R_s: float,
    rng: np.random.Generator = None,
    device: str = "cpu",
    *_,
    angular_range=2 * np.pi
):
    """
    Generate a batch of training data with random target directions.

    Returns:
        x_T: Target samples, shape (batch_size, 2), torch tensor
        target_dir: Target direction on unit circle, shape (batch_size, 2), torch tensor
        errors: Angular errors, shape (batch_size,), numpy array
        rts_clamped: RTs in timesteps, shape (batch_size,), numpy array
        theta_true: True angles per sample, shape (batch_size,), numpy array
    """

    if rng is None:
        rng = np.random.default_rng()

    # Sample random target directions for each item
    theta_true = rng.uniform(0, angular_range, batch_size)

    # Sample errors and RTs
    errors, rts_timesteps, _ = sample_error_and_rt(
        batch_size, sigma_angular, spline_func, gamma_shape, dt, tau_offset, rng
    )

    # Generate target samples via ancestral sampling (with per-sample theta)
    x_T, _, rts_clamped = ancestral_sample_targets(
        errors, rts_timesteps, alpha_bars, R_s, theta_true, rng
    )

    # Convert to torch
    x_T = torch.tensor(x_T, dtype=torch.float32, device=device)

    # Target direction on unit circle (per sample)
    target_dir = torch.tensor(
        np.column_stack([np.cos(theta_true), np.sin(theta_true)]),
        dtype=torch.float32,
        device=device,
    )

    return x_T, target_dir, errors, rts_clamped, theta_true
