import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicGraphLearner(nn.Module):
    """
    Input: X [B, T, N, F]
    Output: A_dyn [B, N, N]
    """
    def __init__(self, in_dim, hid_dim=64, proj_dim=32, topk=None, dropout=0.0):
        super().__init__()
        self.topk = topk
        self.dropout = dropout
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, proj_dim),
        )

    def forward(self, x):
        # x: [B, T, N, F]
        node_feat = x.mean(dim=1)  # [B, N, F]
        h = self.mlp(node_feat)  # [B, N, d]
        logits = torch.matmul(h, h.transpose(-1, -2)) / (h.size(-1) ** 0.5)

        if self.topk is not None and self.topk < h.size(1):
            vals, idx = torch.topk(logits, self.topk, dim=-1)
            mask = torch.full_like(logits, float("-inf"))
            mask.scatter_(-1, idx, vals)
            logits = mask

        adj = F.softmax(logits, dim=-1)
        adj = F.dropout(adj, p=self.dropout, training=self.training)
        return adj