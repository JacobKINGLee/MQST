"""Equation-level implementations for MQST-Net's methodology modules."""

import numpy as np
import pywt
import torch
from torch import nn
from torch.nn import functional as F


def sparsemax(scores):
    """Row-wise Euclidean projection onto the probability simplex."""
    shifted = scores - scores.amax(dim=-1, keepdim=True)
    ordered = shifted.sort(dim=-1, descending=True).values
    cumulative = ordered.cumsum(dim=-1)
    ranks = torch.arange(1, scores.shape[-1] + 1, device=scores.device, dtype=scores.dtype)
    support = 1 + ranks * ordered > cumulative
    size = support.sum(dim=-1, keepdim=True)
    threshold = (cumulative.gather(-1, size - 1) - 1) / size.to(scores.dtype)
    return (shifted - threshold).clamp_min(0)


class TimeFrequencyDecomposition(nn.Module):
    """dwt_rec--tfd_overall: reconstruct raw input, then project twice.

    The fixed DWT/IDWT is linear. Applying it to the temporal basis once exactly
    reproduces symmetric-boundary PyWavelets reconstruction at runtime using
    torch matrix products, without CPU copies or detached trainable features.
    """

    def __init__(self, history, input_features, width, wave="db1", level=1):
        super().__init__()
        if level < 1:
            raise ValueError("DWT level must be positive")
        basis = np.eye(history, dtype=np.float64)
        coefficients = pywt.wavedec(basis, wave, mode="symmetric", level=level, axis=-1)
        trend_coeffs = [coefficients[0]] + [np.zeros_like(c) for c in coefficients[1:]]
        event_coeffs = [np.zeros_like(coefficients[0])] + coefficients[1:]
        trend = pywt.waverec(trend_coeffs, wave, mode="symmetric", axis=-1)[..., :history]
        event = pywt.waverec(event_coeffs, wave, mode="symmetric", axis=-1)[..., :history]
        self.register_buffer("trend_transform", torch.from_numpy(trend))
        self.register_buffer("event_transform", torch.from_numpy(event))
        self.trend_projection = nn.Linear(input_features, width)
        self.event_projection = nn.Linear(input_features, width)

    def decompose(self, x):
        temporal = x.permute(0, 2, 3, 1)
        trend = temporal @ self.trend_transform.to(dtype=x.dtype)
        event = temporal @ self.event_transform.to(dtype=x.dtype)
        return trend.permute(0, 3, 1, 2), event.permute(0, 3, 1, 2)

    def forward(self, x):
        trend, event = self.decompose(x)
        return F.relu(self.trend_projection(trend)), F.relu(self.event_projection(event))


class ElasticKNeighborhood(nn.Module):
    """csd_window_split--csd_elasticK, including the discrete interface.

    Only N^K and M enter LGCDGC. D and P are returned for audit, without adding
    an unreported continuous prior. Prediction MAE cannot train these Q/K maps.
    """

    def __init__(self, input_features, dependency_dim, capacity, lag=1):
        super().__init__()
        if min(capacity, dependency_dim, lag) < 1:
            raise ValueError("K, dependency_dim, and lag must be positive")
        self.capacity, self.lag = capacity, lag
        self.current_projection = nn.Linear(input_features, dependency_dim, bias=False)
        self.history_projection = nn.Linear(input_features, dependency_dim, bias=False)

    def forward(self, x):
        if self.lag >= x.shape[1]:
            raise ValueError("DEKND lag must be smaller than history length")
        current = x[:, -self.lag:].mean(dim=1)
        historical = x[:, :-self.lag].mean(dim=1)
        query = self.current_projection(current)
        key = self.history_projection(historical)
        dependency = (query @ key.transpose(-2, -1) / query.shape[-1] ** 0.5).softmax(dim=-1)
        symmetric = (dependency + dependency.transpose(-2, -1)) / 2
        distribution = sparsemax(symmetric)
        indices = symmetric.topk(min(self.capacity, x.shape[2]), dim=-1).indices
        return indices, distribution.gather(-1, indices) > 0, dependency, distribution


class CompetitiveSpatialGraphs(nn.Module):
    """lgcdgc_proj--lgcdgc_head_agg, with one graph per history step."""

    def __init__(self, input_features, width, heads, epsilon=1e-12):
        super().__init__()
        if heads < 1 or width < 1 or width % heads:
            raise ValueError("Hidden dimension must be divisible by the number of heads")
        if not 0 < epsilon < 1:
            raise ValueError("mask epsilon must be between 0 and 1")
        self.heads, self.head_width, self.epsilon = heads, width // heads, epsilon
        self.input_projection = nn.Linear(input_features, width)
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.global_key = nn.Linear(width, width)
        self.local_key = nn.Linear(width, width)

    def _heads(self, x):
        return x.reshape(*x.shape[:-1], self.heads, self.head_width).permute(0, 1, 3, 2, 4)

    def forward(self, x, indices, mask):
        batch, steps, nodes, _ = x.shape
        if indices.shape[:2] != (batch, nodes) or indices.shape != mask.shape:
            raise ValueError("Expected matching indices/mask [B,N,K]")
        features = self.norm(self.input_projection(x))
        query = self._heads(self.query(features))
        global_key = self._heads(self.global_key(features))
        local_key = self._heads(self.local_key(features))
        # Gather directly, without a [B,T,H,N,N,D] temporary.
        key_by_node = local_key.permute(0, 3, 1, 2, 4)
        batch_index = torch.arange(batch, device=x.device)[:, None, None]
        gathered = key_by_node[batch_index, indices].permute(0, 3, 4, 1, 2, 5)
        global_scores = query @ global_key.transpose(-2, -1) / self.head_width ** 0.5
        local_scores = (query.unsqueeze(-2) * gathered).sum(-1) / self.head_width ** 0.5
        # Literal log(M+epsilon): invalid probabilities are negligible, not zero
        # at finite epsilon. Float32 calculation prevents half-precision underflow.
        dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        log_mask = (mask.to(dtype) + self.epsilon).log()
        local_scores = local_scores.to(dtype) + log_mask[:, None, None]
        scores = torch.cat((global_scores.to(dtype), local_scores), dim=-1)
        fused = scores.softmax(dim=-1).mean(dim=2).to(x.dtype)
        global_graph, local_weights = fused[..., :nodes], fused[..., nodes:]
        dense_local = x.new_zeros(batch, steps, nodes, nodes).scatter_add(
            -1, indices[:, None].expand(-1, steps, -1, -1), local_weights
        )
        # No extra normalization, ReLU, or dropout after the competitive split.
        return global_graph, dense_local, fused


class SampleConvolution(nn.Module):
    """Fig. 5: replication -> conv -> SiLU -> dropout -> conv -> Tanh."""

    def __init__(self, width, dropout, first_kernel=5, second_kernel=3):
        super().__init__()
        if min(first_kernel, second_kernel) < 1:
            raise ValueError("SConv kernels must be positive")
        padding = first_kernel + second_kernel - 2
        self.network = nn.Sequential(
            nn.ReplicationPad2d((padding // 2, padding - padding // 2, 0, 0)),
            nn.Conv2d(width, width, (1, first_kernel)), nn.SiLU(), nn.Dropout(dropout),
            nn.Conv2d(width, width, (1, second_kernel)), nn.Tanh(),
        )

    def forward(self, x):
        return self.network(x.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)


class ResidualMLP(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(width, width)
        )

    def forward(self, x):
        return x + self.layers(x)


class TrendEncoder(nn.Module):
    """fqbe_trend_concat: node/day/week embeddings at every history step."""

    def __init__(self, nodes, width, steps_per_day, layers, dropout):
        super().__init__()
        if min(steps_per_day, layers) < 1:
            raise ValueError("steps_per_day and MLP layers must be positive")
        self.steps_per_day = steps_per_day
        self.spatial = nn.Embedding(nodes, width)
        self.day = nn.Embedding(steps_per_day, width)
        self.week = nn.Embedding(7, width)
        self.input_projection = nn.Linear(4 * width, width)
        self.layers = nn.Sequential(*[ResidualMLP(width, dropout) for _ in range(layers)])

    def forward(self, x, time_features):
        batch, steps, nodes, _ = x.shape
        if time_features.shape[:3] != (batch, steps, nodes) or time_features.shape[-1] < 3:
            raise ValueError("Expected [B,T,N,>=3]: value, time-in-day, day-in-week")
        day_index = torch.floor(time_features[..., 1] * self.steps_per_day + 1e-5).long()
        week_index = time_features[..., 2].long()
        if torch.any((day_index < 0) | (day_index >= self.steps_per_day)):
            raise ValueError("Time-in-day must be in [0,1)")
        if torch.any((week_index < 0) | (week_index >= 7)):
            raise ValueError("Day-in-week must be in [0,7)")
        spatial = self.spatial(torch.arange(nodes, device=x.device))[None, None].expand(batch, steps, -1, -1)
        embedded = torch.cat((x, spatial, self.day(day_index), self.week(week_index)), dim=-1)
        return self.layers(self.input_projection(embedded))


class DynamicDiffusionConvolution(nn.Module):
    """dgcn_timevarying: H + sum_k(A^k H W_k1 + (A^T)^k H W_k2)."""

    def __init__(self, width, steps=2):
        super().__init__()
        if steps < 1:
            raise ValueError("Diffusion steps must be positive")
        self.forward_weights = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(steps)])
        self.backward_weights = nn.ModuleList([nn.Linear(width, width, bias=False) for _ in range(steps)])

    def forward(self, features, graph):
        result, forward, backward = features, features, features
        for forward_weight, backward_weight in zip(self.forward_weights, self.backward_weights):
            forward = graph @ forward
            backward = graph.transpose(-2, -1) @ backward
            result = result + forward_weight(forward) + backward_weight(backward)
        return result


class BranchRelationInteraction(nn.Module):
    """br_stack--br_refine_readout; branch order LL, LG, HL, HG."""

    def __init__(self, width, dropout=0.3):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.inner_norm, self.outer_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * width, width)
        )
        self.readout = nn.Linear(4 * width, width)

    def forward(self, paths):
        if paths.shape[-2] != 4:
            raise ValueError("BRI requires LL, LG, HL, HG")
        query, key, value = self.query(paths), self.key(paths), self.value(paths)
        attention = (query @ key.transpose(-2, -1) / query.shape[-1] ** 0.5).softmax(-1)
        residual = paths + self.output(attention @ value)
        refined = self.outer_norm(residual + self.ffn(self.inner_norm(residual)))
        return self.readout(refined.flatten(-2)), attention
