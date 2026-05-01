from __future__ import annotations

import math

import torch
from torch import nn


class FourierFeatureEncoding(nn.Module):
    """Deterministic sinusoidal features for coordinates and time."""

    def __init__(
        self,
        input_dim: int,
        num_frequencies: int = 6,
        include_input: bool = True,
        max_frequency: float | None = None,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        max_frequency = float(2 ** (num_frequencies - 1)) if max_frequency is None else max_frequency
        frequencies = torch.logspace(0.0, math.log2(max_frequency), steps=num_frequencies, base=2.0)
        self.register_buffer("frequencies", frequencies, persistent=False)

    @property
    def output_dim(self) -> int:
        base = self.input_dim if self.include_input else 0
        return base + 2 * self.input_dim * self.num_frequencies

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        if coordinates.shape[-1] != self.input_dim:
            raise ValueError(f"Expected last dimension {self.input_dim}, received {coordinates.shape[-1]}")
        scaled = coordinates.unsqueeze(-2) * self.frequencies.view(*([1] * (coordinates.ndim - 1)), -1, 1)
        scaled = math.pi * scaled
        sin_cos = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=-2).flatten(start_dim=-2)
        if self.include_input:
            return torch.cat([coordinates, sin_cos], dim=-1)
        return sin_cos
