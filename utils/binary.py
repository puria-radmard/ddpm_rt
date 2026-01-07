"""
Utility functions for diffusion-based reaction time modeling (Binary 2AFC).

This module contains binary-specific functions with support for:
- SAT condition embeddings (5 levels)
- Symmetric contrast-dependent parameters (params(c) = params(-c))
- Continuous correct_direction in [-1, +1]

Shared functions (noising schedule, embeddings, etc.) are imported from utils.py.
"""

import numpy as np
from scipy.interpolate import interp1d
from scipy.stats import norm
import torch
import torch.nn as nn
from torch import Tensor as _T

# Import shared functions from utils
from utils.circular import (
    load_config,
    create_noising_schedule,
    create_noising_schedule_torch,
    get_sinusoidal_embedding,
    ACTIVATION_FUNCS,
)


# =============================================================================
# Analytical functions for Gamma distribution
# =============================================================================


def gamma_cv(shape: np.ndarray) -> np.ndarray:
    """
    Coefficient of variation (SD/mean) for Gamma distribution.

    For Gamma(k, θ) with mean μ = kθ:
        CV = SD/mean = 1/√k

    Only depends on shape parameter, not mean.
    """
    return 1.0 / np.sqrt(shape)


def gamma_skewness(shape: np.ndarray) -> np.ndarray:
    """
    Skewness for Gamma distribution.

    For Gamma(k, θ):
        skewness = 2/√k

    Only depends on shape parameter, not mean.
    """
    return 2.0 / np.sqrt(shape)


def accuracy_to_dprime(p_correct: np.ndarray) -> np.ndarray:
    """
    Convert accuracy to d' for 2AFC task.

    For 2AFC: d' = √2 · Φ⁻¹(p_correct)

    where Φ⁻¹ is the inverse normal CDF (z-score).
    """
    # Clip to avoid infinities
    p_clipped = np.clip(p_correct, 0.001, 0.999)
    return np.sqrt(2) * norm.ppf(p_clipped)


# =============================================================================
# Condition parameter interpolation (symmetric contrast)
# =============================================================================


class ConditionParameters:
    """
    Handles piecewise-linear interpolation of condition parameters.

    Contrast is symmetric: params(c) = params(-c), so we use |c| for lookup.
    Only positive contrast knots are specified in config.
    """

    def __init__(self, config: dict):
        """
        Initialize from config dictionary.

        Args:
            config: Must contain 'conditions' with 'contrast_knots' and 'sat_levels'
        """
        cond_config = config["conditions"]
        self.contrast_knots = np.array(cond_config["contrast_knots"])

        # Validate contrast knots (positive only, ending at 1.0)
        assert (
            self.contrast_knots[-1] == 1.0
        ), f"Last contrast knot must be 1.0, got {self.contrast_knots[-1]}"
        assert np.all(
            self.contrast_knots > 0
        ), "All contrast knots must be positive (symmetric around 0)"
        assert np.all(
            np.diff(self.contrast_knots) > 0
        ), "Contrast knots must be strictly increasing"

        self.n_sat_levels = len(cond_config["sat_levels"])
        self.sat_names = [level["name"] for level in cond_config["sat_levels"]]

        # Build interpolators for each SAT level
        self._build_interpolators(cond_config["sat_levels"])

    def _build_interpolators(self, sat_levels: list):
        """Build scipy interpolators for each parameter at each SAT level."""
        self.interp_p_correct = []
        self.interp_rt_correct_shape = []
        self.interp_rt_correct_mean = []
        self.interp_rt_error_shape = []
        self.interp_rt_error_mean = []

        for level in sat_levels:
            # Extend knots to include 0 by duplicating the first value
            # This handles the case when |contrast| < first knot
            extended_knots = np.concatenate([[0.0], self.contrast_knots])

            def extend_values(vals):
                return np.concatenate([[vals[0]], vals])

            # p_correct
            self.interp_p_correct.append(
                interp1d(
                    extended_knots,
                    extend_values(level["p_correct"]),
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )
            )

            # RT correct
            self.interp_rt_correct_shape.append(
                interp1d(
                    extended_knots,
                    extend_values(level["rt_correct"]["gamma_shape"]),
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )
            )
            self.interp_rt_correct_mean.append(
                interp1d(
                    extended_knots,
                    extend_values(level["rt_correct"]["mean_ms"]),
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )
            )

            # RT error
            self.interp_rt_error_shape.append(
                interp1d(
                    extended_knots,
                    extend_values(level["rt_error"]["gamma_shape"]),
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )
            )
            self.interp_rt_error_mean.append(
                interp1d(
                    extended_knots,
                    extend_values(level["rt_error"]["mean_ms"]),
                    kind="linear",
                    bounds_error=False,
                    fill_value="extrapolate",
                )
            )

    def get_params(self, sat_level: int, contrast: float) -> dict:
        """
        Get interpolated parameters for a given SAT level and contrast.

        Uses |contrast| for symmetric lookup.

        Args:
            sat_level: Integer SAT level (0 to n_sat_levels-1)
            contrast: Contrast value in [-1, +1]

        Returns:
            dict with keys: p_correct, rt_correct_shape, rt_correct_mean_ms,
                           rt_error_shape, rt_error_mean_ms
        """
        assert (
            0 <= sat_level < self.n_sat_levels
        ), f"SAT level must be in [0, {self.n_sat_levels-1}]"
        abs_contrast = np.abs(np.clip(contrast, -1.0, 1.0))

        return {
            "p_correct": float(self.interp_p_correct[sat_level](abs_contrast)),
            "rt_correct_shape": float(
                self.interp_rt_correct_shape[sat_level](abs_contrast)
            ),
            "rt_correct_mean_ms": float(
                self.interp_rt_correct_mean[sat_level](abs_contrast)
            ),
            "rt_error_shape": float(
                self.interp_rt_error_shape[sat_level](abs_contrast)
            ),
            "rt_error_mean_ms": float(
                self.interp_rt_error_mean[sat_level](abs_contrast)
            ),
        }

    def get_params_batch(self, sat_levels: np.ndarray, contrasts: np.ndarray) -> dict:
        """
        Get interpolated parameters for a batch of (SAT level, contrast) pairs.

        Vectorized: processes each SAT level's samples together.

        Args:
            sat_levels: Integer SAT levels, shape (batch_size,)
            contrasts: Contrast values in [-1, +1], shape (batch_size,)

        Returns:
            dict with arrays of shape (batch_size,) for each parameter
        """
        batch_size = len(sat_levels)
        abs_contrasts = np.abs(np.clip(contrasts, -1.0, 1.0))

        p_correct = np.zeros(batch_size)
        rt_correct_shape = np.zeros(batch_size)
        rt_correct_mean_ms = np.zeros(batch_size)
        rt_error_shape = np.zeros(batch_size)
        rt_error_mean_ms = np.zeros(batch_size)

        # Vectorized: process all samples for each SAT level together
        for sl in range(self.n_sat_levels):
            mask = sat_levels == sl
            if mask.sum() == 0:
                continue
            c = abs_contrasts[mask]
            p_correct[mask] = self.interp_p_correct[sl](c)
            rt_correct_shape[mask] = self.interp_rt_correct_shape[sl](c)
            rt_correct_mean_ms[mask] = self.interp_rt_correct_mean[sl](c)
            rt_error_shape[mask] = self.interp_rt_error_shape[sl](c)
            rt_error_mean_ms[mask] = self.interp_rt_error_mean[sl](c)

        return {
            "p_correct": p_correct,
            "rt_correct_shape": rt_correct_shape,
            "rt_correct_mean_ms": rt_correct_mean_ms,
            "rt_error_shape": rt_error_shape,
            "rt_error_mean_ms": rt_error_mean_ms,
        }

    def get_analytical_stats(self, sat_level: int, contrast: float) -> dict:
        """
        Get analytical statistics for RT distributions at given condition.

        Returns:
            dict with: p_correct, dprime,
                      rt_correct_mean, rt_error_mean, rt_diff (error - correct),
                      cv_correct, cv_error, cv_combined,
                      skew_correct, skew_error, skew_combined
        """
        params = self.get_params(sat_level, contrast)

        p_correct = params["p_correct"]
        dprime = accuracy_to_dprime(p_correct)

        # Mean RTs
        rt_c_mean = params["rt_correct_mean_ms"]
        rt_e_mean = params["rt_error_mean_ms"]
        rt_diff = rt_e_mean - rt_c_mean

        # Combined mean (weighted by response probabilities)
        rt_combined_mean = p_correct * rt_c_mean + (1 - p_correct) * rt_e_mean

        # CV and skewness (from shape parameters)
        shape_c = params["rt_correct_shape"]
        shape_e = params["rt_error_shape"]

        cv_c = gamma_cv(shape_c)
        cv_e = gamma_cv(shape_e)

        skew_c = gamma_skewness(shape_c)
        skew_e = gamma_skewness(shape_e)

        # Combined CV and skewness (weighted average as approximation)
        # Note: This is an approximation; true combined distribution is mixture
        cv_combined = p_correct * cv_c + (1 - p_correct) * cv_e
        skew_combined = p_correct * skew_c + (1 - p_correct) * skew_e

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


# =============================================================================
# Sampling responses and RTs for binary 2AFC with conditions
# =============================================================================


def sample_response_and_rt_conditioned(
    n_samples: int,
    params: dict,
    dt: float,
    tau_offset: int = 0,
    rng: np.random.Generator = None,
):
    """
    Sample binary responses and corresponding RTs from condition-dependent distributions.

    Fully vectorized implementation.

    Response_i ~ Bernoulli(p_correct_i)
    RT_i | correct ~ Gamma(shape_correct_i, mean_correct_i / shape_correct_i)
    RT_i | error ~ Gamma(shape_error_i, mean_error_i / shape_error_i)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Handle both scalar and array params
    if np.isscalar(params["p_correct"]):
        p_correct = np.full(n_samples, params["p_correct"])
        rt_c_shape = np.full(n_samples, params["rt_correct_shape"])
        rt_c_mean = np.full(n_samples, params["rt_correct_mean_ms"])
        rt_e_shape = np.full(n_samples, params["rt_error_shape"])
        rt_e_mean = np.full(n_samples, params["rt_error_mean_ms"])
    else:
        p_correct = params["p_correct"]
        rt_c_shape = params["rt_correct_shape"]
        rt_c_mean = params["rt_correct_mean_ms"]
        rt_e_shape = params["rt_error_shape"]
        rt_e_mean = params["rt_error_mean_ms"]

    # Sample binary responses (vectorized)
    responses = (rng.random(n_samples) < p_correct).astype(int)

    # Sample RTs for BOTH correct and error cases (vectorized)
    # Then select based on response
    scale_correct = rt_c_mean / rt_c_shape
    scale_error = rt_e_mean / rt_e_shape

    rts_correct = rng.gamma(shape=rt_c_shape, scale=scale_correct)
    rts_error = rng.gamma(shape=rt_e_shape, scale=scale_error)

    # Select RT based on response
    rts_ms = np.where(responses == 1, rts_correct, rts_error)

    rts_seconds = rts_ms / 1000.0
    rts_timesteps = rts_seconds / dt + tau_offset

    return responses, rts_timesteps, rts_seconds


def ancestral_sample_targets_binary(
    responses: np.ndarray,
    rts_timesteps: np.ndarray,
    alpha_bars: np.ndarray,
    R_s: float,
    correct_direction: np.ndarray = None,
    rng: np.random.Generator = None,
):
    """
    Generate target samples x_T using ancestral sampling for binary 2AFC.
    """
    if rng is None:
        rng = np.random.default_rng()

    n_samples = len(responses)
    T = len(alpha_bars) - 1

    if correct_direction is None:
        correct_direction = np.ones(n_samples)

    rts_clamped = np.clip(np.round(rts_timesteps), 1, T - 1).astype(int)
    alpha_bar_RT = alpha_bars[rts_clamped]

    sign_correct = np.sign(correct_direction)
    sign_correct[sign_correct == 0] = 1
    response_direction = np.where(responses == 1, sign_correct, -sign_correct)
    x_RT = response_direction * R_s

    mean_xT = x_RT / np.sqrt(alpha_bar_RT)
    var_xT = (1 - alpha_bar_RT) / alpha_bar_RT
    std_xT = np.sqrt(var_xT)

    noise = rng.standard_normal(n_samples)
    x_T = mean_xT + std_xT * noise

    return x_T, x_RT, rts_clamped


# =============================================================================
# Forward noising (1D versions)
# =============================================================================


def forward_noise_to_tau_binary(
    x_T: np.ndarray, tau: int, alpha_bars: np.ndarray, rng: np.random.Generator = None
):
    """Apply forward noising to get x_τ from x_T (1D version)."""
    if rng is None:
        rng = np.random.default_rng()

    alpha_bar_tau = alpha_bars[tau]
    noise = rng.standard_normal(x_T.shape)
    x_tau = np.sqrt(alpha_bar_tau) * x_T + np.sqrt(1 - alpha_bar_tau) * noise

    return x_tau, noise


def forward_noise_trajectory_binary(
    x_T: np.ndarray, alpha_bars: np.ndarray, rng: np.random.Generator = None
):
    """
    Generate full forward noising trajectory from x_T to x_0 (1D version).

    Fully vectorized - computes all timesteps at once.
    """
    if rng is None:
        rng = np.random.default_rng()

    T = len(alpha_bars) - 1
    n_samples = x_T.shape[0] if x_T.ndim > 0 else 1
    x_T = np.atleast_1d(x_T)

    # Vectorized: compute all timesteps at once
    # x_tau = sqrt(alpha_bar_tau) * x_T + sqrt(1 - alpha_bar_tau) * noise

    trajectory = np.zeros((T + 1, n_samples))
    trajectory[T] = x_T

    # Generate all noise at once: (T, n_samples)
    noise = rng.standard_normal((T, n_samples))

    # alpha_bars[:T] has shape (T,), x_T has shape (n_samples,)
    # We need broadcasting: (T, 1) * (n_samples,) + (T, 1) * (T, n_samples)
    sqrt_alpha_bar = np.sqrt(alpha_bars[:T])[:, None]  # (T, 1)
    sqrt_one_minus = np.sqrt(1 - alpha_bars[:T])[:, None]  # (T, 1)

    trajectory[:T] = sqrt_alpha_bar * x_T[None, :] + sqrt_one_minus * noise

    return trajectory


# =============================================================================
# Behavioral readout (1D versions)
# =============================================================================


def compute_empirical_rt_binary(trajectory: np.ndarray, R_s: float) -> np.ndarray:
    """
    Compute empirical RT from denoised trajectories (1D version).

    Vectorized implementation.
    RT = first timestep where |x| ≥ R_s (or -1 if never)
    """
    T_plus_1, n_samples = trajectory.shape
    magnitudes = np.abs(trajectory)

    # Find crossings: shape (T+1, n_samples), True where crossed
    crossed = magnitudes >= R_s

    # For each sample, find first crossing (or -1 if none)
    # Use argmax on crossed - it returns first True, but we need to check if any True exists
    any_crossed = crossed.any(axis=0)  # (n_samples,)
    first_crossing = crossed.argmax(axis=0)  # (n_samples,) - returns 0 if no True!

    # Set to -1 where no crossing occurred
    rts = np.where(any_crossed, first_crossing, -1)

    return rts


def compute_empirical_response_binary(
    trajectory: np.ndarray, R_s: float, correct_direction: np.ndarray = None
) -> np.ndarray:
    """
    Compute empirical binary response at the crossing point (1D version).

    Vectorized implementation.
    Response = 1 if crossed at correct boundary, 0 if crossed at incorrect boundary
    """
    T_plus_1, n_samples = trajectory.shape
    rts = compute_empirical_rt_binary(trajectory, R_s)

    if correct_direction is None:
        correct_direction = np.ones(n_samples)

    sign_correct = np.sign(correct_direction)
    sign_correct[sign_correct == 0] = 1

    # Initialize with NaN for non-crossing samples
    responses = np.full(n_samples, np.nan)

    # Get crossing mask
    crossed = rts >= 0

    if crossed.any():
        # Get x values at crossing points (only for samples that crossed)
        crossed_idx = np.where(crossed)[0]
        x_cross = trajectory[rts[crossed], crossed_idx]

        # Response is 1 if sign matches correct direction
        responses[crossed] = (np.sign(x_cross) == sign_correct[crossed]).astype(float)

    return responses


# =============================================================================
# Torch versions for training (1D)
# =============================================================================


def prepare_training_batch_all_timesteps_binary(x_T: _T, alpha_bars: _T, T: int):
    """Prepare training batch with all timesteps for parallel computation (1D version)."""
    device = x_T.device
    batch_size = x_T.shape[0]

    tau = torch.arange(T, device=device)
    x_T_expanded = x_T[:, None]
    alpha_bar_tau = alpha_bars[:T]

    noise = torch.randn(batch_size, T, device=device)

    sqrt_alpha_bar = torch.sqrt(alpha_bar_tau)[None, :]
    sqrt_one_minus_alpha_bar = torch.sqrt(1 - alpha_bar_tau)[None, :]

    x_tau = sqrt_alpha_bar * x_T_expanded + sqrt_one_minus_alpha_bar * noise

    return x_tau, noise, tau


# =============================================================================
# Batch generation for training
# =============================================================================


def generate_training_batch_binary(
    batch_size: int,
    cond_params: ConditionParameters,
    dt: float,
    tau_offset: int,
    alpha_bars: np.ndarray,
    R_s: float,
    rng: np.random.Generator = None,
    device: str = "cpu",
):
    """Generate a batch of training data for binary 2AFC with conditions."""
    if rng is None:
        rng = np.random.default_rng()

    sat_levels = rng.integers(0, cond_params.n_sat_levels, size=batch_size)
    contrasts = rng.uniform(-1.0, 1.0, size=batch_size).astype(np.float32)

    params = cond_params.get_params_batch(sat_levels, contrasts)
    correct_direction = rng.uniform(-1.0, 1.0, size=batch_size).astype(np.float32)

    responses, rts_timesteps, rts_seconds = sample_response_and_rt_conditioned(
        batch_size, params, dt, tau_offset, rng
    )

    x_T, x_RT, rts_clamped = ancestral_sample_targets_binary(
        responses, rts_timesteps, alpha_bars, R_s, correct_direction, rng
    )

    x_T = torch.tensor(x_T, dtype=torch.float32, device=device)
    correct_dir = torch.tensor(correct_direction, dtype=torch.float32, device=device)
    sat_levels_t = torch.tensor(sat_levels, dtype=torch.long, device=device)
    contrasts_t = torch.tensor(contrasts, dtype=torch.float32, device=device)

    return (
        x_T,
        correct_dir,
        sat_levels_t,
        contrasts_t,
        responses,
        rts_clamped,
        rts_seconds,
    )


# =============================================================================
# Neural network for noise prediction (1D, with SAT embedding)
# =============================================================================


class NoisePredictorBinary(nn.Module):
    """
    MLP that predicts noise ε from noised sample x_τ, timestep τ,
    correct direction, and SAT condition.
    """

    def __init__(
        self,
        time_embed_dim: int = 16,
        sat_embed_dim: int = 8,
        n_sat_levels: int = 5,
        hidden_dims: list = [64, 64],
        activation_type: str = "relu",
    ):
        super().__init__()

        self.activation_type = activation_type
        self.time_embed_dim = time_embed_dim
        self.sat_embed_dim = sat_embed_dim
        self.n_sat_levels = n_sat_levels

        self.sat_embedding = nn.Embedding(n_sat_levels, sat_embed_dim)

        input_dim = 1 + 1 + 1 + sat_embed_dim + time_embed_dim

        layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(ACTIVATION_FUNCS[self.activation_type]())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(
        self, x: _T, correct_dir: _T, sat_level: _T, contrast: _T, tau: _T
    ) -> _T:
        """Forward pass."""
        time_emb = get_sinusoidal_embedding(tau, self.time_embed_dim)
        sat_emb = self.sat_embedding(sat_level)

        if x.dim() == 2:
            batch_size, T_steps = x.shape

            correct_dir_exp = correct_dir[:, None, None].expand(-1, T_steps, -1)
            contrast_exp = contrast[:, None, None].expand(-1, T_steps, -1)
            sat_emb_exp = sat_emb[:, None, :].expand(-1, T_steps, -1)
            time_emb_exp = time_emb[None, :, :].expand(batch_size, -1, -1)
            x_exp = x[:, :, None]

            inp = torch.cat(
                [x_exp, correct_dir_exp, contrast_exp, sat_emb_exp, time_emb_exp],
                dim=-1,
            )
            out = self.network(inp)
            return out.squeeze(-1)
        else:
            inp = torch.cat(
                [
                    x[:, None],
                    correct_dir[:, None],
                    contrast[:, None],
                    sat_emb,
                    time_emb,
                ],
                dim=-1,
            )
            out = self.network(inp)
            return out.squeeze(-1)


# =============================================================================
# Denoising (generation) - 1D version
# =============================================================================


def denoise_trajectory_binary(
    model: NoisePredictorBinary,
    correct_dir: _T,
    sat_level: _T,
    contrast: _T,
    alpha_bars: _T,
    betas: _T,
    T: int,
    batch_size: int,
    device: str = "cpu",
):
    """Generate samples by denoising from x_0 ~ N(0, 1) to x_T (1D version)."""
    model.eval()

    with torch.no_grad():
        x = torch.randn(batch_size, device=device)

        trajectory = torch.zeros(T + 1, batch_size, device=device)
        trajectory[0] = x

        eps_preds = torch.zeros(T, batch_size, device=device)

        for tau in range(T):
            tau_tensor = torch.tensor([tau], device=device).expand(batch_size)

            eps_pred = model(x, correct_dir, sat_level, contrast, tau_tensor)
            eps_preds[tau] = eps_pred

            alpha_bar_t = alpha_bars[tau]
            alpha_bar_t_next = alpha_bars[tau + 1]
            beta_t = betas[tau]

            alpha_t = 1 - beta_t

            xT_pred = (x - torch.sqrt(1 - alpha_bar_t) * eps_pred) / torch.sqrt(
                alpha_bar_t
            )

            if tau < T - 1:
                mean = (
                    torch.sqrt(alpha_bar_t_next) * beta_t * xT_pred
                    + torch.sqrt(alpha_t) * (1 - alpha_bar_t_next) * x
                ) / (1 - alpha_bar_t)
                var = beta_t * (1 - alpha_bar_t_next) / (1 - alpha_bar_t)
                x = mean + torch.sqrt(var) * torch.randn_like(x)
            else:
                x = xT_pred

            trajectory[tau + 1] = x

    return trajectory, trajectory[T], eps_preds
