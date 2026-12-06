"""MS-DiT: Multi-Source Conditioned Diffusion Transformer with Adaptive Cross-Modal Gating.

Supports 4 controlled ablation configurations on the same DiT backbone:
  - 'sem_only' : Single-source Semantic-conditioned DiT (adaLN-Zero)
  - 'sem_edge' : Dual-source Semantic + Structural Edge DiT (Cross-Attention)
  - 'concat'   : Multi-source Semantic + Edge + Color DiT with naive additive/concat input fusion
  - 'ms_dit'   : Proposed MS-DiT with Dual-Source Cross-Attention + Adaptive Spatial-Timestep Gating (ACMG)
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """Create (1, grid_size*grid_size, embed_dim) 2D sinusoidal positional embeddings."""
    assert embed_dim % 4 == 0
    half_dim = embed_dim // 2
    omega = torch.arange(half_dim // 2, dtype=torch.float32) / (half_dim / 2.0)
    omega = 1.0 / (10000.0 ** omega)

    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    yy, xx = torch.meshgrid(grid_h, grid_w, indexing="ij")
    yy = yy.reshape(-1, 1) * omega.unsqueeze(0)
    xx = xx.reshape(-1, 1) * omega.unsqueeze(0)

    emb_h = torch.cat([torch.sin(yy), torch.cos(yy)], dim=1)
    emb_w = torch.cat([torch.sin(xx), torch.cos(xx)], dim=1)
    emb = torch.cat([emb_h, emb_w], dim=1)
    return emb.unsqueeze(0)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, freq_dim: int = 128):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(
            nn.Linear(freq_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t in [0, 1] -> scale to [0, 1000] for rich sinusoidal frequencies
        t_scaled = t * 1000.0
        half = self.freq_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t_scaled[:, None].float() * freqs[None, :]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return self.mlp(emb)


class MultiHeadAttn(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, attn_drop: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = attn_drop

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: Optional[torch.Tensor] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if kv_in is None:
            kv_in = q_in
        B, Nq, D = q_in.shape
        Nk = kv_in.shape[1]

        q = self.q_proj(q_in).reshape(B, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).reshape(B, Nk, self.num_heads, self.head_dim).transpose(1, 2)

        if not return_attn:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
            out = out.transpose(1, 2).reshape(B, Nq, D)
            return self.out_proj(out), None

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn_weights = attn.softmax(dim=-1)
        out = (attn_weights @ v).transpose(1, 2).reshape(B, Nq, D)
        return self.out_proj(out), attn_weights


class ConditionTokenizer(nn.Module):
    """Lightweight convolutional tokenizer projecting a spatial condition map to patch tokens."""

    def __init__(self, in_channels: int, hidden_size: int, patch_size: int):
        super().__init__()
        mid = hidden_size // 2
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, mid, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, mid),
            nn.SiLU(),
            nn.Conv2d(mid, hidden_size, kernel_size=patch_size // 2, stride=patch_size // 2),
        )
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, x: torch.Tensor, pos_embed: torch.Tensor) -> torch.Tensor:
        tokens = self.net(x).flatten(2).transpose(1, 2)
        return self.norm(tokens + pos_embed)


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class ACMGDiTBlock(nn.Module):
    """DiT Block with adaLN-Zero + Optional Dual-Source Cross-Attention & Adaptive Spatial-Timestep Gating."""

    def __init__(
        self,
        hidden_size: int,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        fusion_type: str = "ms_dit",
    ) -> None:
        super().__init__()
        self.fusion_type = fusion_type

        # Standard DiT Self-Attention + MLP with adaLN-Zero
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.self_attn = MultiHeadAttn(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # 6 modulation params for self-attn & mlp (+ 1 cross gate if cross-attn enabled)
        num_mod = 7 if fusion_type in ("sem_edge", "ms_dit") else 6
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, num_mod * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

        if fusion_type in ("sem_edge", "ms_dit"):
            self.norm_cross_q = nn.LayerNorm(hidden_size, eps=1e-6)
            self.cross_edge = MultiHeadAttn(hidden_size, num_heads=num_heads)

        if fusion_type == "ms_dit":
            self.cross_color = MultiHeadAttn(hidden_size, num_heads=num_heads)
            # Adaptive Spatial-Timestep Gating Network: predicts (g_edge, g_color) per token
            self.gate_net = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size // 2),
                nn.SiLU(),
                nn.Linear(hidden_size // 2, 2),
            )

    def forward(
        self,
        x: torch.Tensor,
        c_cond: torch.Tensor,
        t_edge: Optional[torch.Tensor] = None,
        t_color: Optional[torch.Tensor] = None,
        return_extras: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        extras: Dict[str, torch.Tensor] = {}
        mods = self.adaLN_modulation(c_cond)
        if self.fusion_type in ("sem_edge", "ms_dit"):
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp, gate_cross = mods.chunk(7, dim=1)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods.chunk(6, dim=1)

        # 1. Self-Attention
        sa_out, sa_attn = self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa), return_attn=return_extras)
        x = x + gate_msa.unsqueeze(1) * sa_out
        if return_extras and sa_attn is not None:
            extras["self_attn"] = sa_attn

        # 2. Multi-Source Cross-Modal Fusion
        if self.fusion_type == "sem_edge" and t_edge is not None:
            q_in = self.norm_cross_q(x)
            edge_out, edge_attn = self.cross_edge(q_in, t_edge, return_attn=return_extras)
            x = x + (1.0 + gate_cross.unsqueeze(1)) * edge_out
            if return_extras and edge_attn is not None:
                extras["cross_attn_edge"] = edge_attn

        elif self.fusion_type == "ms_dit" and t_edge is not None and t_color is not None:
            q_in = self.norm_cross_q(x)
            edge_out, edge_attn = self.cross_edge(q_in, t_edge, return_attn=return_extras)
            color_out, color_attn = self.cross_color(q_in, t_color, return_attn=return_extras)

            # Adaptive Spatial-Timestep Gating: (B, N, 2) -> [g_edge, g_color]
            c_expand = c_cond.unsqueeze(1).expand(-1, x.shape[1], -1)
            gate_logits = self.gate_net(torch.cat([q_in, c_expand], dim=-1))
            gates = F.softmax(gate_logits, dim=-1)  # (B, N, 2)
            g_edge = gates[:, :, 0:1]
            g_color = gates[:, :, 1:2]

            fused_cross = g_edge * edge_out + g_color * color_out
            x = x + (1.0 + gate_cross.unsqueeze(1)) * fused_cross

            if return_extras:
                if edge_attn is not None:
                    extras["cross_attn_edge"] = edge_attn
                if color_attn is not None:
                    extras["cross_attn_color"] = color_attn
                extras["gate_weights"] = gates

        # 3. Feed-Forward MLP
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x, extras


class FinalLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)


class MSDiT(nn.Module):
    """Multi-Source Conditioned Diffusion Transformer (MS-DiT) for 64x64 Image Generation."""

    def __init__(
        self,
        img_size: int = 64,
        patch_size: int = 4,
        in_channels: int = 3,
        hidden_size: int = 256,
        depth: int = 6,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        num_classes: int = 10,
        mode: str = "ms_dit",
    ) -> None:
        super().__init__()
        assert mode in ("sem_only", "sem_edge", "concat", "ms_dit")
        self.mode = mode
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.grid_size = img_size // patch_size
        self.num_tokens = self.grid_size * self.grid_size
        self.hidden_size = hidden_size

        # Input patch embedding
        if mode == "concat":
            # Naive early concatenation of noisy image (3) + edge (2) + color (3) = 8 channels
            self.x_embedder = nn.Conv2d(in_channels + 5, hidden_size, kernel_size=patch_size, stride=patch_size)
        else:
            self.x_embedder = nn.Conv2d(in_channels, hidden_size, kernel_size=patch_size, stride=patch_size)

        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = nn.Embedding(num_classes + 1, hidden_size)  # +1 for unconditional CFG token
        self.null_class_id = num_classes

        pos_embed = get_2d_sincos_pos_embed(hidden_size, self.grid_size)
        self.register_buffer("pos_embed", pos_embed, persistent=False)

        if mode in ("sem_edge", "ms_dit"):
            self.edge_tokenizer = ConditionTokenizer(in_channels=2, hidden_size=hidden_size, patch_size=patch_size)
        if mode == "ms_dit":
            self.color_tokenizer = ConditionTokenizer(in_channels=3, hidden_size=hidden_size, patch_size=patch_size)

        self.blocks = nn.ModuleList(
            [
                ACMGDiTBlock(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    fusion_type=mode,
                )
                for _ in range(depth)
            ]
        )
        self.final_layer = FinalLayer(hidden_size, patch_size, in_channels)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        p = self.patch_size
        g = self.grid_size
        c = self.in_channels
        x = x.reshape(x.shape[0], g, g, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, g * p, g * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor,
        edge_map: Optional[torch.Tensor] = None,
        color_map: Optional[torch.Tensor] = None,
        return_extras: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.mode == "concat":
            assert edge_map is not None and color_map is not None
            x_in = torch.cat([x, edge_map, color_map], dim=1)
        else:
            x_in = x

        tokens = self.x_embedder(x_in).flatten(2).transpose(1, 2) + self.pos_embed
        c_cond = self.t_embedder(t) + self.y_embedder(y)

        t_edge = self.edge_tokenizer(edge_map, self.pos_embed) if (self.mode in ("sem_edge", "ms_dit") and edge_map is not None) else None
        t_color = self.color_tokenizer(color_map, self.pos_embed) if (self.mode == "ms_dit" and color_map is not None) else None

        last_extras: Dict[str, torch.Tensor] = {}
        mid_features = None
        mid_idx = len(self.blocks) // 2

        for idx, blk in enumerate(self.blocks):
            want = return_extras and (idx == len(self.blocks) - 1)
            tokens, blk_extras = blk(tokens, c_cond, t_edge=t_edge, t_color=t_color, return_extras=want)
            if idx == mid_idx:
                mid_features = tokens
            if want:
                last_extras = blk_extras

        out = self.unpatchify(self.final_layer(tokens, c_cond))
        if return_extras:
            last_extras["mid_features"] = mid_features.mean(dim=1)  # (B, D) pooled semantic-spatial feature
            last_extras["final_features"] = tokens.mean(dim=1)      # (B, D)
            return out, last_extras
        return out
