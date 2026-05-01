from __future__ import annotations

import torch
import torch.nn.functional as F


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    mask = mask.to(values.device, values.dtype)
    denom = mask.sum().clamp_min(1.0)
    return (values * mask).sum() / denom


def mse_response_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if prediction.shape != target.shape:
        return F.mse_loss(prediction.reshape(-1), target.reshape(-1))
    mask = query_mask[:, None, :, None] if query_mask is not None else None
    return _masked_mean((prediction - target) ** 2, mask)


def global_load_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if prediction.shape != target.shape:
        min_time = min(prediction.shape[1], target.shape[1])
        prediction = prediction[:, :min_time]
        target = target[:, :min_time]
    return F.mse_loss(prediction, target)


def temporal_smoothness_loss(response: torch.Tensor, query_mask: torch.Tensor | None = None) -> torch.Tensor:
    if response.shape[1] < 3:
        return response.new_tensor(0.0)
    curvature = response[:, 2:] - 2.0 * response[:, 1:-1] + response[:, :-2]
    mask = query_mask[:, None, :, None] if query_mask is not None else None
    return _masked_mean(curvature**2, mask)


def acceleration_consistency_loss(response: torch.Tensor, dt: float = 1.0, query_mask: torch.Tensor | None = None) -> torch.Tensor:
    if response.shape[-1] < 6 or response.shape[1] < 3:
        return response.new_tensor(0.0)
    displacement = response[..., 0:3]
    acceleration = response[..., 3:6]
    approx = torch.zeros_like(displacement)
    approx[:, 1:-1] = (displacement[:, 2:] - 2.0 * displacement[:, 1:-1] + displacement[:, :-2]) / max(dt * dt, 1.0e-8)
    approx[:, 0] = approx[:, 1]
    approx[:, -1] = approx[:, -2]
    mask = query_mask[:, None, :, None] if query_mask is not None else None
    return _masked_mean((approx - acceleration) ** 2, mask)


def spectral_magnitude_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    query_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if prediction.shape != target.shape or prediction.shape[1] < 4:
        return prediction.new_tensor(0.0)
    pred_mag = torch.abs(torch.fft.rfft(prediction, dim=1))
    target_mag = torch.abs(torch.fft.rfft(target, dim=1))
    mask = query_mask[:, None, :, None] if query_mask is not None else None
    return _masked_mean(torch.abs(pred_mag - target_mag), mask)


def total_training_loss(
    outputs: dict[str, torch.Tensor | None],
    batch: dict[str, torch.Tensor],
    weights: dict[str, float] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    weights = weights or {
        "response": 1.0,
        "load": 0.5,
        "smoothness": 0.05,
        "acceleration": 0.05,
        "spectral": 0.1,
    }
    pred_response = outputs["response_sequence"]
    pred_load = outputs["global_load_sequence"]
    target_response = batch["response_sequence"]
    target_load = batch["global_load_sequence"]
    query_mask = batch.get("query_mask")

    response_mse = mse_response_loss(pred_response, target_response, query_mask)
    load_mse = global_load_loss(pred_load, target_load)
    smoothness = temporal_smoothness_loss(pred_response, query_mask)
    acceleration = acceleration_consistency_loss(pred_response, query_mask=query_mask)
    spectral = spectral_magnitude_loss(pred_response, target_response, query_mask)
    total = (
        weights["response"] * response_mse
        + weights["load"] * load_mse
        + weights["smoothness"] * smoothness
        + weights["acceleration"] * acceleration
        + weights["spectral"] * spectral
    )
    parts = {
        "response_mse": float(response_mse.detach().cpu()),
        "load_mse": float(load_mse.detach().cpu()),
        "smoothness": float(smoothness.detach().cpu()),
        "acceleration": float(acceleration.detach().cpu()),
        "spectral": float(spectral.detach().cpu()),
        "total": float(total.detach().cpu()),
    }
    return total, parts
