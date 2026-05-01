from __future__ import annotations

import torch
from torch import nn

from .fourier_features import FourierFeatureEncoding
from .neural_operator import CrossAttentionNeuralOperatorBlock


class OceanCFDNeuralOperator(nn.Module):
    """Foundation-model-inspired neural operator for CFD-driven structural response."""

    def __init__(
        self,
        hidden_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        num_fourier_frequencies: int = 5,
        descriptor_dim: int = 7,
        response_dim: int = 7,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.response_dim = response_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.num_fourier_frequencies = num_fourier_frequencies
        self.descriptor_dim = descriptor_dim

        self.coordinate_encoder = FourierFeatureEncoding(3, num_fourier_frequencies, include_input=True)
        self.time_encoder = FourierFeatureEncoding(1, num_fourier_frequencies, include_input=True)
        self.descriptor_encoder = nn.Sequential(
            nn.Linear(descriptor_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        field_dim = 1 + self.coordinate_encoder.output_dim + self.time_encoder.output_dim + hidden_dim
        query_dim = self.coordinate_encoder.output_dim + self.time_encoder.output_dim + hidden_dim
        self.field_tokenizer = nn.Sequential(
            nn.Linear(field_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.query_tokenizer = nn.Sequential(
            nn.Linear(query_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=2 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.operator_blocks = nn.ModuleList(
            [CrossAttentionNeuralOperatorBlock(hidden_dim, num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.response_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, response_dim),
        )
        self.global_head = nn.Sequential(
            nn.LayerNorm(2 * hidden_dim),
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 6),
        )

    def forward(
        self,
        pressure_values: torch.Tensor,
        cfd_coordinates: torch.Tensor,
        query_coordinates: torch.Tensor,
        descriptors: torch.Tensor,
        cfd_mask: torch.Tensor | None = None,
        query_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | None]:
        if pressure_values.ndim != 3:
            raise ValueError("pressure_values must have shape [batch, time, num_cfd_points]")
        if cfd_coordinates.ndim == 2:
            cfd_coordinates = cfd_coordinates.unsqueeze(0).expand(pressure_values.shape[0], -1, -1)
        if query_coordinates.ndim == 2:
            query_coordinates = query_coordinates.unsqueeze(0).expand(pressure_values.shape[0], -1, -1)
        bsz, steps, num_cfd = pressure_values.shape
        num_query = query_coordinates.shape[1]
        device = pressure_values.device

        if cfd_mask is None:
            cfd_mask = torch.ones(bsz, num_cfd, dtype=torch.bool, device=device)
        if query_mask is None:
            query_mask = torch.ones(bsz, num_query, dtype=torch.bool, device=device)

        time = torch.linspace(0.0, 1.0, steps, device=device, dtype=pressure_values.dtype).view(1, steps, 1)
        time_features = self.time_encoder(time).expand(bsz, steps, -1)
        if descriptors.shape[-1] < self.descriptor_dim:
            pad_width = self.descriptor_dim - descriptors.shape[-1]
            descriptors = torch.cat([descriptors, descriptors.new_zeros(*descriptors.shape[:-1], pad_width)], dim=-1)
        elif descriptors.shape[-1] > self.descriptor_dim:
            descriptors = descriptors[..., : self.descriptor_dim]
        descriptor_features = self.descriptor_encoder(descriptors).view(bsz, 1, 1, self.hidden_dim)

        cfd_features = self.coordinate_encoder(cfd_coordinates)
        field_input = torch.cat(
            [
                pressure_values.unsqueeze(-1),
                cfd_features[:, None, :, :].expand(bsz, steps, num_cfd, -1),
                time_features[:, :, None, :].expand(bsz, steps, num_cfd, -1),
                descriptor_features.expand(bsz, steps, num_cfd, self.hidden_dim),
            ],
            dim=-1,
        )
        field_tokens = self.field_tokenizer(field_input)
        field_tokens = field_tokens * cfd_mask[:, None, :, None].float()
        field_context = field_tokens.sum(dim=2) / cfd_mask.sum(dim=1).clamp_min(1.0)[:, None, None]
        temporal_context = self.temporal_encoder(field_context)
        field_tokens = field_tokens + temporal_context[:, :, None, :]

        query_features = self.coordinate_encoder(query_coordinates)
        query_input = torch.cat(
            [
                query_features[:, None, :, :].expand(bsz, steps, num_query, -1),
                time_features[:, :, None, :].expand(bsz, steps, num_query, -1),
                descriptor_features.expand(bsz, steps, num_query, self.hidden_dim),
            ],
            dim=-1,
        )
        query_tokens = self.query_tokenizer(query_input) + temporal_context[:, :, None, :]
        query_tokens = query_tokens * query_mask[:, None, :, None].float()

        attention_weights = None
        for index, block in enumerate(self.operator_blocks):
            query_tokens, attention = block(
                query_tokens,
                field_tokens,
                cfd_mask=cfd_mask,
                return_attention=return_attention and index == len(self.operator_blocks) - 1,
            )
            if attention is not None:
                attention_weights = attention
        query_tokens = query_tokens * query_mask[:, None, :, None].float()
        response = self.response_head(query_tokens)
        response = response * query_mask[:, None, :, None].float()

        query_context = query_tokens.sum(dim=2) / query_mask.sum(dim=1).clamp_min(1.0)[:, None, None]
        global_input = torch.cat([temporal_context, query_context], dim=-1)
        global_load = self.global_head(global_input)
        return {
            "response_sequence": response,
            "global_load_sequence": global_load,
            "attention_weights": attention_weights,
        }

    def architecture_config(self) -> dict[str, int]:
        return {
            "hidden_dim": self.hidden_dim,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "num_fourier_frequencies": self.num_fourier_frequencies,
            "descriptor_dim": self.descriptor_dim,
            "response_dim": self.response_dim,
        }
