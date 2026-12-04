"""MQST-Net aligned to the current manuscript's Methodology equations.

Internal layout is [B,T,N,C]. Public input is [B,C,N,T], output [B,Tp,N,Cy].
See the reproduction guide for the DEKND gradient limitation.
"""

import warnings

from modules import (
    BranchRelationInteraction, CompetitiveSpatialGraphs, DynamicDiffusionConvolution,
    ElasticKNeighborhood, SampleConvolution, TimeFrequencyDecomposition, TrendEncoder,
)

import torch
from torch import nn


class MQSTNet(nn.Module):
    branch_order = ("LL", "LG", "HL", "HG")

    def __init__(self, args):
        super().__init__()
        self.history, self.horizon, self.nodes = args.lag, args.horizon, args.num_nodes
        self.input_features = getattr(args, "input_features", 1)
        self.output_features = getattr(args, "output_features", 1)
        width = args.channels
        if self.history < 2 or self.horizon < 1 or self.nodes < 1:
            raise ValueError("Require history >= 2, horizon >= 1, num_nodes >= 1")
        if getattr(args, "layers", 1) != 1:
            raise ValueError("The methodology defines one TFD/CSD/FQBE/BRI pipeline; layers must be 1")
        warnings.warn(
            "DEKND follows the manuscript literally: discrete indices/masks cannot "
            "transmit forecasting-loss gradients to its Q/K projections. "
            "See the reproduction guide.", UserWarning, stacklevel=2,
        )
        self.tfd = TimeFrequencyDecomposition(self.history, self.input_features, width, args.wave, args.level)
        self.deknd = ElasticKNeighborhood(
            self.input_features, getattr(args, "dependency_dim", width),
            min(args.K, self.nodes), getattr(args, "pim_d", 1),
        )
        self.csd = CompetitiveSpatialGraphs(
            self.input_features, width, getattr(args, "heads", 4), getattr(args, "mask_epsilon", 1e-12)
        )
        self.trend_encoder = TrendEncoder(
            self.nodes, width, args.steps_per_day, getattr(args, "MLP_layer", 3), args.dropout
        )
        self.event_encoder = SampleConvolution(
            width, args.dropout, getattr(args, "sconv_k1", 5), getattr(args, "sconv_k2", 3)
        )
        # Eq. dgcn_timevarying defines one W_{k,1}/W_{k,2} family, with no
        # branch superscript; reuse that operator on the four graph/input pairs.
        self.diffusion = DynamicDiffusionConvolution(width, getattr(args, "diffusion_steps", 2))
        self.bri = BranchRelationInteraction(width, args.dropout)
        # Flatten T*D per node so exactly two FC layers can map T to Tp.
        self.readout = nn.Sequential(
            nn.Linear(self.history * width, width), nn.ReLU(),
            nn.Linear(width, self.horizon * self.output_features),
        )

    def forward(self, input, pre_time_embed=None, return_details=False):
        if input.ndim != 4:
            raise ValueError("Expected input [B,C,N,T]")
        x = input.permute(0, 3, 2, 1)
        if tuple(x.shape[1:]) != (self.history, self.nodes, self.input_features):
            raise ValueError("Input dimensions do not match the model configuration")
        trend, event = self.tfd(x)
        indices, mask, dependency, selection = self.deknd(x)
        global_graph, local_graph, fused = self.csd(x, indices, mask)
        if pre_time_embed is None:
            raise ValueError("Per-time-step day/week features are required by TrendMLP")
        trend = self.trend_encoder(trend, pre_time_embed)
        event = self.event_encoder(event)
        paths = torch.stack([
            self.diffusion(trend, local_graph),
            self.diffusion(trend, global_graph),
            self.diffusion(event, local_graph),
            self.diffusion(event, global_graph),
        ], dim=-2)
        fused_features, branch_attention = self.bri(paths)
        batch = x.shape[0]
        node_history = fused_features.permute(0, 2, 1, 3).reshape(batch, self.nodes, -1)
        prediction = self.readout(node_history).reshape(
            batch, self.nodes, self.horizon, self.output_features
        ).permute(0, 2, 1, 3)
        if return_details:
            return prediction, {
                "global": global_graph, "local": local_graph, "fused": fused,
                "local_indices": indices, "local_mask": mask, "dependency": dependency,
                "selection": selection, "branch_attention": branch_attention, "branch_features": paths,
            }
        return prediction, global_graph, local_graph, fused


STIDGCN = MQSTNet  # Compatibility import only; old model weights cannot be reused.
