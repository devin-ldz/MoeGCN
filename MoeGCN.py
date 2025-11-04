import torch
import torch.nn as nn
import torch.nn.functional as F
from GCN import GCNConv
from utils import compute_prior_scores


def silu(x):
    return x * F.sigmoid(x)

class MoeGCN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_nodes,
        num_experts,
        num_layers,
        dropout_p,
        alpha,
        beta,
        gamma,
        num_share,
        ablation,
        device
    ):
        super().__init__()

        self.ablation = ablation
        self.num_layers = num_layers
        self.num_experts = num_experts
        self.num_nodes = num_nodes
        self.dropout_p = dropout_p
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.num_share = num_share
        self.device = device
        self.prior = None

        # === 1. 动态构建专家层 ===
        self.experts = nn.ModuleList()
        for i in range(num_layers):
            if i == 0:
                in_dim, out_dim = in_channels, hidden_channels
            elif i == num_layers - 1:
                in_dim, out_dim = hidden_channels, out_channels
            else:
                in_dim, out_dim = hidden_channels, hidden_channels

            if self.ablation:
                layer = GCNConv(in_dim, out_dim, num_experts, ablation=True)
            else:
                layer = nn.ModuleList([
                    GCNConv(in_dim, out_dim, k=j + 1) for j in range(num_experts)
                ])
            self.experts.append(layer)

        # === 2. 每层 gating 权重 ===
        self.gate_weights = nn.ParameterList([
            nn.Parameter(torch.ones(num_nodes, num_experts))
            for _ in range(num_layers)
        ])

        # 初始化参数
        self.reset_parameters()

    def reset_parameters(self):
        for i, layer in enumerate(self.experts):
            if self.ablation:
                layer.reset_parameters()
            else:
                for expert in layer:
                    expert.reset_parameters()

    def forward(self, x, edge_index, y=None):
        if self.prior is None:
            self.prior = compute_prior_scores(
                x, edge_index, self.num_experts, self.alpha, self.beta, self.gamma, self.num_share, y
            ).to(self.device)
            self.prior[self.prior == 0] = float("-inf")

        mask = (self.prior > 0)

        out = x
        for layer_idx in range(self.num_layers):
            gate = self.gate_weights[layer_idx].masked_fill(~mask, float('-inf'))
            gate = F.softmax(gate, dim=1).unsqueeze(-1)

            layer = self.experts[layer_idx]
            if self.ablation:
                expert_outputs = layer(out, edge_index)
            else:
                expert_outputs = [expert(out, edge_index) for expert in layer]
                expert_outputs = torch.stack(expert_outputs, dim=1)

            expert_outputs = silu(expert_outputs)
            out = torch.sum(expert_outputs * gate, dim=1)
            out = F.dropout(out, p=self.dropout_p, training=self.training)

        return F.log_softmax(out, dim=1)
