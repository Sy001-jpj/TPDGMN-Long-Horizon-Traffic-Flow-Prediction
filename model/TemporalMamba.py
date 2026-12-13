# model/TemporalMamba.py
import torch
import torch.nn as nn
from model.AGCN import AVWGCN

try:
    from mamba_ssm import Mamba  # CUDA kernel based selective state space model
    _MAMBA_IMPORT_ERROR = None
except Exception as e:
    Mamba = None
    _MAMBA_IMPORT_ERROR = e


class MambaResidualBlock(nn.Module):
    """PreNorm + Residual 的 Mamba block，适合当作 backbone 层堆叠。"""
    def __init__(self, d_model, d_state=32, d_conv=2, expand=2, dropout=0.1,gate_init=0.1):
        super().__init__()
        if Mamba is None:
            raise ImportError(
                f"mamba-ssm 未正确安装或导入失败：{_MAMBA_IMPORT_ERROR}\n"
                f"请先 pip install mamba-ssm causal-conv1d，并确认 CUDA/nvcc 环境。"
            )
        self.norm = nn.LayerNorm(d_model)
        self.mamba = Mamba(d_model=d_model, d_state=d_state, d_conv=d_conv, expand=expand)
        self.drop = nn.Dropout(dropout)

        ###################################
         # ✅ 残差门控：让 Mamba “可控参与”
        self.gate = nn.Parameter(torch.tensor(gate_init))  # 标量门控，初始小一点
        ##################################

    def forward(self, x):
        # x: (B, L, D)
        y = self.drop(self.mamba(self.norm(x)))
        g = torch.sigmoid(self.gate)          # (0,1)
        return x + g * y


class NodeWiseMambaEncoder(nn.Module):
    """
    对每个节点独立做时间编码：把 (B, T, N, Din) reshape 成 (B*N, T, Dmodel) 送入 Mamba。
    输出回到 (B, T, N, H).
    """
    def __init__(
        self,
        input_dim: int,
        d_model: int,
        hidden_dim: int,
        n_layers: int = 2,
        d_state: int = 32,
        d_conv: int = 2,
        expand: int = 2,
        dropout: float = 0.1,
        spatial_mix: bool = False,
        cheb_k: int | None = None,
        embed_dim: int | None = None,
        spatial_gate_init: float = 0.1,
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([
            MambaResidualBlock(d_model, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
            for _ in range(n_layers)
        ])
        self.out_proj = nn.Identity() if d_model == hidden_dim else nn.Linear(d_model, hidden_dim)

        if spatial_mix:
            if cheb_k is None or embed_dim is None:
                raise ValueError("启用 spatial_mix 需要提供 cheb_k 和 embed_dim。")
            self.spatial_mixer = AVWGCN(hidden_dim, hidden_dim, cheb_k, embed_dim)
            self.spatial_gate = nn.Parameter(torch.tensor(spatial_gate_init))
        else:
            self.spatial_mixer = None
            self.spatial_gate = None

    def forward(self, x, node_embeddings=None):
        # x: (B, T, N, Din)
        B, T, N, Din = x.shape
        x = self.in_proj(x)  # (B, T, N, Dmodel)

        # (B, T, N, D) -> (B, N, T, D) -> (B*N, T, D)
        x = x.permute(0, 2, 1, 3).contiguous().view(B * N, T, -1)

        for blk in self.blocks:
            x = blk(x)

        x = self.out_proj(x)  # (B*N, T, H)

        # (B*N, T, H) -> (B, N, T, H) -> (B, T, N, H)
        x = x.view(B, N, T, -1).permute(0, 2, 1, 3).contiguous()
        if self.spatial_mixer is not None:
            if node_embeddings is None:
                raise ValueError("启用 spatial_mix 需要 node_embeddings。")
            x2 = x.reshape(B * T, N, -1)
            x2 = self.spatial_mixer(x2, node_embeddings).view(B, T, N, -1)
            gate = torch.sigmoid(self.spatial_gate)
            x = x + gate * x2
        return x
