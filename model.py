"""MQST-Net forecasting model."""

from modules import (
    BranchRelationInteraction,
    CompetitiveSpatialGraphs,
    DynamicDiffusionConvolution,
    ElasticKNeighborhood,
    SampleConvolution,
    TimeFrequencyDecomposition,
    TrendEncoder,
)

import torch
from torch import nn


class MQSTNet(nn.Module):
    def __init__(
        self,
        *,
        history,
        horizon,
        num_nodes,
        input_features,
        output_features,
        width,
        wavelet,
        wavelet_level,
        wavelet_mode,
        dependency_width,
        neighbor_capacity,
        recent_steps,
        attention_heads,
        mask_epsilon,
        steps_per_day,
        trend_layers,
        event_kernel_sizes,
        diffusion_steps,
        dropout,
    ):
        super().__init__()
        if history < 2:
            raise ValueError("History must contain at least two time steps")
        if min(horizon, num_nodes, input_features, output_features) < 1:
            raise ValueError("Horizon, node count, and feature counts must be positive")
        if not 0 < recent_steps < history:
            raise ValueError("The recent window must be shorter than the history")

        self.history = history
        self.horizon = horizon
        self.nodes = num_nodes
        self.input_features = input_features
        self.output_features = output_features

        self.tfd = TimeFrequencyDecomposition(
            history, input_features, width, wavelet, wavelet_level, wavelet_mode
        )
        self.deknd = ElasticKNeighborhood(input_features, dependency_width, neighbor_capacity, recent_steps)
        self.csd = CompetitiveSpatialGraphs(input_features, width, attention_heads, mask_epsilon)
        self.trend_encoder = TrendEncoder(num_nodes, width, steps_per_day, trend_layers, dropout)
        self.event_encoder = SampleConvolution(width, dropout, *event_kernel_sizes)
        self.diffusion = DynamicDiffusionConvolution(width, diffusion_steps)
        self.bri = BranchRelationInteraction(width, dropout)
        self.readout = nn.Sequential(
            nn.Linear(history * width, width),
            nn.ReLU(),
            nn.Linear(width, horizon * output_features),
        )

    def forward(self, observations, calendar):
        """Forecast [B, horizon, N, C_out] from [B, C_in, N, history]."""
        expected = (self.input_features, self.nodes, self.history)
        if observations.ndim != 4 or tuple(observations.shape[1:]) != expected:
            raise ValueError("Observation dimensions must match [B, C_in, N, history]")

        x = observations.permute(0, 3, 2, 1)
        trend, event = self.tfd(x)
        indices, mask = self.deknd(x)
        global_graph, local_graph = self.csd(x, indices, mask)
        trend = self.trend_encoder(trend, calendar)
        event = self.event_encoder(event)

        paths = torch.stack([
            self.diffusion(trend, local_graph),
            self.diffusion(trend, global_graph),
            self.diffusion(event, local_graph),
            self.diffusion(event, global_graph),
        ], dim=-2)
        batch = x.shape[0]
        node_history = self.bri(paths).permute(0, 2, 1, 3).reshape(batch, self.nodes, -1)
        return self.readout(node_history).reshape(
            batch, self.nodes, self.horizon, self.output_features
        ).permute(0, 2, 1, 3)
