from __future__ import annotations

import torch


def approximate_pressure_integral(
    pressure_values: torch.Tensor,
    cfd_coordinates: torch.Tensor,
    cfd_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    radius = torch.linalg.norm(cfd_coordinates[..., :2], dim=-1).clamp_min(1.0e-6)
    normals = torch.cat(
        [
            cfd_coordinates[..., :2] / radius.unsqueeze(-1),
            torch.full_like(radius.unsqueeze(-1), 0.1),
        ],
        dim=-1,
    )
    if cfd_mask is not None:
        mask = cfd_mask.float()
        pressure_values = pressure_values * mask[:, None, :]
        normals = normals * mask[:, :, None]
        denom = mask.sum(dim=1).clamp_min(1.0)
    else:
        denom = torch.full((pressure_values.shape[0],), pressure_values.shape[-1], device=pressure_values.device)
    area = 2.0 * torch.pi * radius.mean(dim=1).clamp_min(1.0) * 34.0 / denom
    local = pressure_values[..., None] * normals[:, None, :, :] * area[:, None, None, None]
    force = local.sum(dim=2)
    moment = torch.cross(cfd_coordinates[:, None, :, :].expand_as(local), local, dim=-1).sum(dim=2)
    return torch.cat([force, moment], dim=-1)


def finite_difference_acceleration(displacement: torch.Tensor, dt: float = 1.0) -> torch.Tensor:
    acceleration = torch.zeros_like(displacement)
    if displacement.shape[1] < 3:
        return acceleration
    acceleration[:, 1:-1] = (displacement[:, 2:] - 2.0 * displacement[:, 1:-1] + displacement[:, :-2]) / max(
        dt * dt, 1.0e-8
    )
    acceleration[:, 0] = acceleration[:, 1]
    acceleration[:, -1] = acceleration[:, -2]
    return acceleration
