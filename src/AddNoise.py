"""Capacity-calibrated additive Gaussian noise for PyTorch tensors.

Fit once with AddNoise(train_set, channelcapacity, channel_category), then call
the instance on each batch. Capacity is measured in nats per flattened sample
and is calibrated using the empirical training covariance.
"""

import math

import torch
from torch import nn
from torch.utils.data import DataLoader

__all__ = ["AddNoise", "InformationControl"]


@torch.no_grad()
def _covariance(train_data, batch_size, device):
    """Merge batch means and centered sums without materializing the dataset."""
    batches = (train_data if isinstance(train_data, DataLoader)
               else DataLoader(train_data, batch_size=batch_size, shuffle=False))
    count = 0
    for batch in batches:
        samples = batch[0] if isinstance(batch, (tuple, list)) else batch
        if samples.shape[0] == 0:
            continue
        shape = tuple(samples.shape[1:])
        if count and shape != sample_shape:
            raise ValueError("All calibration samples must have the same shape.")
        x = samples.to(device=device, dtype=torch.float64).reshape(len(samples), -1)
        batch_mean = x.mean(dim=0)
        centered = x - batch_mean
        if count == 0:
            sample_shape = shape
            scatter = centered.T @ centered
            mean = batch_mean
        else:
            delta = batch_mean - mean
            total = count + len(x)
            scatter.addmm_(centered.T, centered)
            scatter.addr_(delta, delta, alpha=count * len(x) / total)
            mean = mean + delta * (len(x) / total)
        count += len(x)
    if count < 2:
        raise ValueError("Calibration requires at least two samples.")
    covariance = scatter / (count - 1)
    if covariance.numel() == 0 or not covariance.isfinite().all():
        raise ValueError("Calibration requires finite, nonempty features.")
    return covariance, sample_shape


def _target(capacity):
    value = float(capacity)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("channelcapacity must be positive and finite.")
    return value


def _scale(capacity_at, target):
    """Bracket the monotone capacity curve and return the feasible endpoint."""
    low, high = 0.0, 1.0
    while capacity_at(high) > target:
        low, high = high, high * 2
        if not math.isfinite(high):
            raise ValueError("Required noise variance exceeds float64 range.")
    if low == 0:
        while capacity_at(high / 2) <= target:
            high /= 2
            if high / 2 == 0:
                raise ValueError("Required noise variance is below float64 range.")
        low = high / 2
    for _ in range(48):
        mid = low + (high - low) / 2
        if capacity_at(mid) > target:
            low = mid
        else:
            high = mid
    return high


class _Calibration:
    """Empirical channel statistics used only during fitting."""

    def __init__(self, train_data, device, *, batch_size=128):
        self.covariance, self.sample_shape = _covariance(train_data, batch_size, device)
        self.diag_sig = self.covariance.diagonal()
        self.d = self.diag_sig.numel()
        self._spectrum = None

    def _eigensystem(self):
        if self._spectrum is None:
            values, vectors = torch.linalg.eigh(self.covariance)
            self._spectrum = values.clamp_min_(0), vectors
        return self._spectrum

    def VillianControl(self, epsilon):
        target = _target(epsilon)
        values, _ = self._eigensystem()
        if values.max() == 0:
            return torch.zeros_like(values)
        def capacity(scale):
            return torch.log1p(values / scale).sum().item() / 2
        return torch.full_like(values, _scale(capacity, target))

    def WhitenControl(self, epsilon):
        rate = 2 * (_target(epsilon) / self.d)
        # Stable reciprocal of exp(rate) - 1, including at large rates.
        values, _ = self._eigensystem()
        return values * (math.exp(-rate) / -math.expm1(-rate)) + 1e-8

    def PersonalizedControl(self, epsilon, beta):
        target = _target(epsilon)
        weights = torch.as_tensor(beta, device=self.covariance.device, dtype=self.covariance.dtype).reshape(-1)
        if weights.numel() != self.d or not weights.isfinite().all() or (weights <= 0).any():
            raise ValueError("beta must contain one positive finite weight per feature.")
        if self.diag_sig.max() == 0:
            return torch.zeros_like(weights)

        # Preserve the two bounds of the original personalized controller.
        # Recover all trailing-block regressions with one reverse Cholesky.
        # The original construction uses eig's column order with diag_sig.
        basis = torch.linalg.eig(self.covariance).eigenvectors.real
        proxy = (basis * self.diag_sig) @ basis.T
        factor, info = torch.linalg.cholesky_ex(proxy.flip((0, 1)))
        marginal = self.diag_sig / weights
        has_factor = info.item() == 0
        if has_factor:
            innovations = factor.diagonal().square().flip((0,))
            identity = torch.eye(self.d, device=factor.device, dtype=factor.dtype)
            inverse = torch.linalg.solve_triangular(factor, identity, upper=False)
            residual = (factor.diagonal()[:, None] * inverse).flip((0, 1))
            residual_ratio = (residual.square() @ weights) / weights
            signal_ratio = innovations / weights

        def capacity(scale):
            bound = torch.log1p(marginal / scale).sum()
            if has_factor:
                conditional = torch.log(signal_ratio / scale + residual_ratio).sum()
                bound = torch.minimum(bound, conditional)
            return bound.item() / 2

        return weights * _scale(capacity, target)

    def GetEigenSpace(self):
        return self._eigensystem()[1]


class InformationControl(_Calibration):
    """Compatibility interface for the float32 sampling loop in train.py."""

    def __init__(self, args, train_data, device, *, batch_size=128):
        super().__init__(train_data, device, batch_size=batch_size)

    def VillianControl(self, epsilon):
        return super().VillianControl(epsilon).float()

    def WhitenControl(self, epsilon):
        return super().WhitenControl(epsilon).float()

    def PersonalizedControl(self, epsilon, beta):
        return super().PersonalizedControl(epsilon, beta).float()

    def GetEigenSpace(self):
        # Legacy train.py multiplies this matrix by float32 standard normals.
        return super().GetEigenSpace().float()


class AddNoise(nn.Module):
    """Fit a channel on calibration data and perturb individual samples or batches.

    train_data accepts a tensor [N, ...], a Dataset or a batched DataLoader
    yielding inputs or (inputs, labels). Use the same preprocessing at fit
    and training time. natural uses isotropic noise, white uses covariance
    eigenvectors, and personalized uses independent feature-wise noise with
    variance proportional to beta. Supply positive beta weights in flattened
    sample order or in the sample shape. device selects the fitting device.
    """

    def __init__(self, train_data, channelcapacity, channel_category="natural",
                 *, beta=None, batch_size=128, device="cpu"):
        super().__init__()
        self.channelcapacity = _target(channelcapacity)
        self.channel_category = channel_category
        if channel_category not in ("natural", "white", "personalized"):
            raise ValueError("channel_category must be natural, white or personalized.")
        if (channel_category == "personalized") != (beta is not None):
            raise ValueError("Supply beta only for the personalized channel, where it is required.")
        fit = _Calibration(train_data, device, batch_size=batch_size)
        self.sample_shape = fit.sample_shape
        if channel_category == "white":
            variance = fit.WhitenControl(self.channelcapacity)
        elif channel_category == "natural":
            variance = fit.VillianControl(self.channelcapacity)
        else:
            variance = fit.PersonalizedControl(self.channelcapacity, beta)
        if not variance.isfinite().all():
            raise ValueError("Computed noise variance exceeds the supported range.")
        self.register_buffer("noise_std", variance.sqrt().detach())
        self.register_buffer("basis", fit.GetEigenSpace() if channel_category == "white" else None)

    def perturb(self, inputs, *, generator=None):
        """Return a new noisy tensor with the same shape, device and floating dtype."""
        if not isinstance(inputs, torch.Tensor) or not inputs.is_floating_point():
            raise TypeError("inputs must be a floating-point PyTorch tensor.")
        if tuple(inputs.shape) == self.sample_shape:
            size = 1
        elif inputs.ndim >= 1 and tuple(inputs.shape[1:]) == self.sample_shape:
            size = len(inputs)
        else:
            raise ValueError(f"Expected sample shape {self.sample_shape}, optionally batched.")
        noise = torch.randn((size, self.noise_std.numel()), device=inputs.device,
                            dtype=inputs.dtype, generator=generator)
        noise = noise * self.noise_std.to(inputs)
        if self.basis is not None:
            noise = noise @ self.basis.to(inputs).T
        return inputs + noise.reshape_as(inputs)

    def forward(self, inputs, *, generator=None):
        return self.perturb(inputs, generator=generator)
