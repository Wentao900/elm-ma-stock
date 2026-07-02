from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from src.memory.counterfactual_memory import (
    build_counterfactual_case_prototype_features,
    build_counterfactual_case_token_frame,
    default_counterfactual_feature_columns,
    train_panel_learned_retriever,
)

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset, BatchSampler, Sampler
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    DataLoader = None
    TensorDataset = None
    BatchSampler = None
    Sampler = None

from src.eval.experiment_revision import (
    add_derived_features,
    add_scope_columns,
    daily_rank_score,
    filter_dates,
    load_prediction,
    purge_embargo_audit,
    write_parquet,
    write_table,
)
from src.eval.statistical_tests import benjamini_hochberg, infer_daily_delta
from src.eval.trading_metrics import cumulative_return, max_drawdown, sharpe_ratio
from src.data.chart_pipeline import merge_chart_embeddings
from src.utils import ensure_dir, get_logger

log = get_logger("src.models.residual_rank_deep")
SCOPES = ["scope_all", "scope_event", "scope_reliable_event", "scope_activated", "scope_earnings", "scope_mid_4_10d"]


@dataclass
class ResidualRankFit:
    model: nn.Module
    feature_cols: list[str]
    feature_median: np.ndarray
    feature_mean: np.ndarray
    feature_std: np.ndarray
    seq_len: int
    device: str
    best_epoch: int
    best_val_rankic: float
    backbone: str
    context_cols: list[str]
    chart_cols: list[str]


@dataclass
class SequenceBatch:
    price: np.ndarray
    target: np.ndarray
    target_multi: np.ndarray
    meta: pd.DataFrame
    context: np.ndarray
    chart: np.ndarray
    sample_weight: np.ndarray
    base_score: np.ndarray


class IndexBatchSampler(Sampler[list[int]]):
    def __init__(self, batches: list[np.ndarray]):
        self.batches = [np.asarray(b, dtype=np.int64).tolist() for b in batches if len(b) > 0]

    def __iter__(self):
        yield from self.batches

    def __len__(self) -> int:
        return len(self.batches)


def _require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("Residual rank deep models require PyTorch.")


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int) -> None:
        super().__init__()
        self.chomp_size = int(chomp_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size <= 0:
            return x
        return x[:, :, :-self.chomp_size]


class TemporalBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float) -> None:
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            Chomp1d(padding),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x + self.net(x))


class TCNBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_blocks: int, kernel_size: int, dropout: float) -> None:
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.tcn = nn.Sequential(*[TemporalBlock(hidden_dim, kernel_size, 2**i, dropout) for i in range(num_blocks)])
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.input_proj(x).transpose(1, 2)
        z = self.tcn(z).transpose(1, 2)
        return z[:, -1, :]


class ResidualRankPatchTSTBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        patch_len: int,
        stride: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
    ) -> None:
        super().__init__()
        import math

        n_patches = (seq_len - patch_len) // stride + 1
        if n_patches <= 0:
            raise ValueError(f"invalid PatchTST configuration: seq_len={seq_len} patch_len={patch_len} stride={stride}")

        class PositionalEncoding(nn.Module):
            def __init__(self, dim: int, max_len: int):
                super().__init__()
                pe = torch.zeros(max_len, dim)
                position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
                div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
                pe[:, 0::2] = torch.sin(position * div)
                pe[:, 1::2] = torch.cos(position * div)
                self.register_buffer("pe", pe.unsqueeze(0))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.pe[:, : x.size(1)]

        self.seq_len = seq_len
        self.patch_len = patch_len
        self.stride = stride
        self.input_dim = input_dim
        self.n_patches = n_patches
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_enc = PositionalEncoding(d_model, n_patches)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.output_dim = d_model * n_patches

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, n_feat = x.shape
        if seq_len != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {seq_len}")
        xc = x.permute(0, 2, 1).contiguous().view(bsz * n_feat, seq_len)
        patches = xc.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        z = self.patch_embed(patches)
        z = self.pos_enc(z)
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            z = self.encoder(z)
        z = self.norm(z)
        z = z.reshape(bsz, n_feat, -1).mean(dim=1)
        return z


class DynamicPatchTSTBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        seq_len: int,
        patch_len: int,
        stride: int,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
        dropout: float,
        context_dim: int,
        min_effective_len: float,
        gate_temperature: float,
        horizon_min: float,
        horizon_max: float,
    ) -> None:
        super().__init__()
        import math

        n_patches = (seq_len - patch_len) // stride + 1
        if n_patches <= 0:
            raise ValueError(f"invalid DynamicPatchTST configuration: seq_len={seq_len} patch_len={patch_len} stride={stride}")

        class PositionalEncoding(nn.Module):
            def __init__(self, dim: int, max_len: int):
                super().__init__()
                pe = torch.zeros(max_len, dim)
                position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
                div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
                pe[:, 0::2] = torch.sin(position * div)
                pe[:, 1::2] = torch.cos(position * div)
                self.register_buffer("pe", pe.unsqueeze(0))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return x + self.pe[:, : x.size(1)]

        self.seq_len = int(seq_len)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.input_dim = int(input_dim)
        self.n_patches = int(n_patches)
        self.min_effective_len = float(min_effective_len)
        self.gate_temperature = float(gate_temperature)
        self.horizon_min = float(horizon_min)
        self.horizon_max = float(horizon_max)
        self.patch_embed = nn.Linear(patch_len, d_model)
        self.pos_enc = PositionalEncoding(d_model, n_patches)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        controller_in_dim = max(1, int(context_dim)) + 1
        self.controller = nn.Sequential(
            nn.Linear(controller_in_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 3),
        )
        ages = torch.arange(self.seq_len - 1, -1, -1, dtype=torch.float32)
        self.register_buffer("ages", ages.unsqueeze(0))
        self.output_dim = d_model

    def _controller_input(self, x: torch.Tensor, context_x: torch.Tensor | None) -> torch.Tensor:
        price_summary = x.mean(dim=(1, 2), keepdim=False).unsqueeze(-1)
        if context_x is None or context_x.shape[-1] == 0:
            context_summary = torch.zeros((x.shape[0], self.controller[0].in_features - 1), device=x.device, dtype=x.dtype)
        else:
            need = self.controller[0].in_features - 1
            if context_x.shape[-1] >= need:
                context_summary = context_x[:, :need]
            else:
                context_summary = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
        return torch.cat([price_summary, context_summary], dim=-1)

    def forward_with_aux(self, x: torch.Tensor, context_x: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz, seq_len, n_feat = x.shape
        if seq_len != self.seq_len:
            raise ValueError(f"expected seq_len={self.seq_len}, got {seq_len}")
        controller_in = self._controller_input(x, context_x)
        raw = self.controller(controller_in)
        max_extra = max(float(self.seq_len) - self.min_effective_len, 1.0)
        effective_len = self.min_effective_len + max_extra * torch.sigmoid(raw[:, :1])
        tau = 0.25 + torch.nn.functional.softplus(raw[:, 1:2]) * self.gate_temperature
        horizon_span = max(self.horizon_max - self.horizon_min, 1e-6)
        predicted_horizon = self.horizon_min + horizon_span * torch.sigmoid(raw[:, 2:3])
        horizon_mid = 0.5 * (self.horizon_min + self.horizon_max)
        horizon_half_span = max(0.5 * horizon_span, 1e-6)
        horizon_shift = (predicted_horizon - horizon_mid) / horizon_half_span
        len_adjust_budget = max(1.0, 0.35 * (float(self.seq_len) - self.min_effective_len))
        adjusted_len = (effective_len + len_adjust_budget * horizon_shift).clamp(self.min_effective_len, float(self.seq_len))
        gate = torch.sigmoid((adjusted_len - self.ages.to(x.device)) / tau).unsqueeze(-1)
        x = x * gate
        xc = x.permute(0, 2, 1).contiguous().view(bsz * n_feat, seq_len)
        patches = xc.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        z = self.patch_embed(patches)
        z = self.pos_enc(z)
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            z = self.encoder(z)
        z = self.norm(z)
        z = z.reshape(bsz, n_feat, self.n_patches, -1).mean(dim=1)
        patch_gate = gate.squeeze(-1)[:, self.patch_len - 1 :: self.stride]
        patch_gate = patch_gate[:, : self.n_patches].unsqueeze(-1)
        pooled = (z * patch_gate).sum(dim=1)
        denom = patch_gate.sum(dim=1).clamp_min(1e-6)
        aux = {
            "dynamic_effective_len": effective_len.squeeze(-1),
            "dynamic_adjusted_len": adjusted_len.squeeze(-1),
            "dynamic_gate_tau": tau.squeeze(-1),
            "dynamic_gate_mean": gate.squeeze(-1).mean(dim=1),
            "predicted_horizon": predicted_horizon.squeeze(-1),
        }
        return pooled / denom, aux

    def forward(self, x: torch.Tensor, context_x: torch.Tensor | None = None) -> torch.Tensor:
        pooled, _ = self.forward_with_aux(x, context_x)
        return pooled


class FusionContextMLP(nn.Module):
    def __init__(self, context_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChartOnlyBackbone(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CounterfactualCaseEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        *,
        d_model: int,
        n_heads: int,
        n_layers: int,
        d_ff: int,
    ) -> None:
        super().__init__()
        candidate_widths = [10, 8, 6, 5, 4, 2]
        token_width = next((w for w in candidate_widths if input_dim % w == 0), None)
        if token_width is None:
            raise ValueError(f"counterfactual case encoder expects input_dim divisible by one of {candidate_widths}, got {input_dim}")
        self.token_width = int(token_width)
        self.num_tokens = input_dim // self.token_width
        self.num_latents = 4
        self.context_proj = nn.LazyLinear(d_model)
        self.token_proj = nn.Sequential(
            nn.Linear(self.token_width, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.token_type = nn.Embedding(max(self.num_tokens, 1), d_model)
        self.view_type = nn.Embedding(3, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.latents = nn.Parameter(torch.randn(1, self.num_latents, d_model) * 0.02)
        self.pre_norm = nn.LayerNorm(d_model)
        self.pre_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        latent_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.latent_decoder = nn.TransformerDecoder(latent_layer, num_layers=max(1, n_layers // 2))
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.cross_decoder = nn.TransformerDecoder(dec_layer, num_layers=max(1, n_layers // 2))
        self.norm = nn.LayerNorm(d_model)
        self.case_score_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.out = nn.Sequential(
            nn.Linear(d_model * 6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.output_dim = hidden_dim

    def forward_with_aux(self, x: torch.Tensor, context_x: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        bsz = x.shape[0]
        toks = x.reshape(bsz, self.num_tokens, self.token_width)
        z = self.token_proj(toks)
        ids = torch.arange(self.num_tokens, device=x.device).reshape(1, -1)
        z = z + self.token_type(ids)
        if self.num_tokens % 3 == 0:
            tokens_per_view = self.num_tokens // 3
            view_ids = torch.arange(self.num_tokens, device=x.device) // max(tokens_per_view, 1)
            view_ids = view_ids.clamp_max(2).reshape(1, -1)
            z = z + self.view_type(view_ids)
        cls = self.cls_token.expand(bsz, -1, -1)
        z = torch.cat([cls, z], dim=1)
        if context_x is None or context_x.shape[-1] == 0:
            query = torch.zeros((bsz, 1, z.shape[-1]), device=x.device, dtype=x.dtype)
        else:
            query = self.context_proj(context_x).unsqueeze(1)
        z = self.pre_norm(z)
        z = z + self.pre_fuse(torch.cat([z, query.expand(-1, z.shape[1], -1)], dim=-1))
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_mem_efficient=False, enable_math=True):
            z = self.encoder(z)
            latent_seed = self.latents.expand(bsz, -1, -1) + query.expand(-1, self.num_latents, -1)
            latent_out = self.latent_decoder(latent_seed, z)
            decoded = self.cross_decoder(query, z)
        z = self.norm(z)
        token_only = z[:, 1:, :]
        pooled = token_only.mean(dim=1)
        cls_out = z[:, 0, :]
        query_out = decoded.squeeze(1)
        latent_pool = latent_out.mean(dim=1)
        token_query = query_out.unsqueeze(1).expand(-1, token_only.shape[1], -1)
        token_scores = self.case_score_head(torch.cat([token_only, token_query], dim=-1)).squeeze(-1)
        token_weights = torch.softmax(token_scores, dim=-1)
        if self.num_tokens % 3 == 0:
            tokens_per_view = self.num_tokens // 3
            support_tokens = token_only[:, :tokens_per_view, :]
            contradict_tokens = token_only[:, tokens_per_view : 2 * tokens_per_view, :]
            control_tokens = token_only[:, 2 * tokens_per_view :, :]
            support_w = torch.softmax(token_scores[:, :tokens_per_view], dim=-1)
            contradict_w = torch.softmax(token_scores[:, tokens_per_view : 2 * tokens_per_view], dim=-1)
            control_w = torch.softmax(token_scores[:, 2 * tokens_per_view :], dim=-1)
            support_pool = (support_tokens * support_w.unsqueeze(-1)).sum(dim=1)
            contradict_pool = (contradict_tokens * contradict_w.unsqueeze(-1)).sum(dim=1)
            control_pool = (control_tokens * control_w.unsqueeze(-1)).sum(dim=1)
        else:
            support_pool = pooled
            contradict_pool = pooled
            control_pool = pooled
            support_w = token_weights
            contradict_w = token_weights
            control_w = token_weights
        fused = torch.cat(
            [
                0.5 * (cls_out + pooled),
                query_out,
                latent_pool,
                support_pool - contradict_pool,
                support_pool - control_pool,
                contradict_pool - control_pool,
            ],
            dim=-1,
        )
        out = self.out(fused)
        aux = {
            "cf_case_token_norm": toks.norm(dim=-1).mean(dim=-1),
            "cf_case_query_norm": query_out.norm(dim=-1),
            "cf_case_cls_norm": cls_out.norm(dim=-1),
            "cf_case_latent_norm": latent_pool.norm(dim=-1),
            "cf_case_token_score_mean": token_scores.mean(dim=-1),
            "cf_case_support_weight_mean": support_w.mean(dim=-1),
            "cf_case_contradict_weight_mean": contradict_w.mean(dim=-1),
            "cf_case_control_weight_mean": control_w.mean(dim=-1),
            "cf_case_support_score": support_w.max(dim=-1).values,
            "cf_case_contradict_score": contradict_w.max(dim=-1).values,
            "cf_case_control_score": control_w.max(dim=-1).values,
        }
        return out, aux

    def forward(self, x: torch.Tensor, context_x: torch.Tensor | None = None) -> torch.Tensor:
        out, _ = self.forward_with_aux(x, context_x)
        return out


class DynamicChartBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        context_dim: int,
        horizon_min: float,
        horizon_max: float,
    ) -> None:
        super().__init__()
        self.horizon_min = float(horizon_min)
        self.horizon_max = float(horizon_max)
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.controller = nn.Sequential(
            nn.Linear(max(1, context_dim) + input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3),
        )
        self.output_dim = hidden_dim

    def _controller_input(self, chart_x: torch.Tensor, context_x: torch.Tensor | None) -> torch.Tensor:
        if context_x is None or context_x.shape[-1] == 0:
            context_part = torch.zeros((chart_x.shape[0], self.controller[0].in_features - chart_x.shape[-1]), device=chart_x.device, dtype=chart_x.dtype)
        else:
            need = self.controller[0].in_features - chart_x.shape[-1]
            if context_x.shape[-1] >= need:
                context_part = context_x[:, :need]
            else:
                context_part = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
        return torch.cat([chart_x, context_part], dim=-1)

    def forward_with_aux(self, chart_x: torch.Tensor, context_x: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        z = self.net(chart_x)
        ctrl = self.controller(self._controller_input(chart_x, context_x))
        chart_time_gate = torch.sigmoid(ctrl[:, 0:1])
        chart_tau = 0.25 + torch.nn.functional.softplus(ctrl[:, 1:2])
        horizon_span = max(self.horizon_max - self.horizon_min, 1e-6)
        predicted_horizon = self.horizon_min + horizon_span * torch.sigmoid(ctrl[:, 2:3])
        horizon_mid = 0.5 * (self.horizon_min + self.horizon_max)
        horizon_scale = (predicted_horizon / max(horizon_mid, 1e-6)).clamp(0.5, 1.5)
        gated = z * chart_time_gate * horizon_scale
        aux = {
            "chart_time_gate": chart_time_gate.squeeze(-1),
            "chart_gate_tau": chart_tau.squeeze(-1),
            "chart_predicted_horizon": predicted_horizon.squeeze(-1),
        }
        return gated, aux

    def forward(self, chart_x: torch.Tensor, context_x: torch.Tensor | None = None) -> torch.Tensor:
        gated, _ = self.forward_with_aux(chart_x, context_x)
        return gated


class MultiScaleChartBackbone(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        dropout: float,
        context_dim: int,
        num_scales: int,
        router_temperature: float,
        horizon_min: float,
        horizon_max: float,
    ) -> None:
        super().__init__()
        self.num_scales = int(num_scales)
        self.router_temperature = max(1e-3, float(router_temperature))
        self.horizon_min = float(horizon_min)
        self.horizon_max = float(horizon_max)
        if self.num_scales <= 1 or input_dim % self.num_scales != 0:
            raise ValueError(f"invalid multi-scale chart input_dim={input_dim} num_scales={num_scales}")
        self.scale_dim = input_dim // self.num_scales
        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(self.scale_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                )
                for _ in range(self.num_scales)
            ]
        )
        self.scale_gate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(max(1, context_dim) + self.scale_dim, hidden_dim // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim // 2, 1),
                )
                for _ in range(self.num_scales)
            ]
        )
        self.expert_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(hidden_dim + max(1, context_dim)),
                    nn.Linear(hidden_dim + max(1, context_dim), max(hidden_dim // 2, 8)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(max(hidden_dim // 2, 8), 1),
                )
                for _ in range(self.num_scales)
            ]
        )
        self.router = nn.Sequential(
            nn.Linear(max(1, context_dim) + input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_scales),
        )
        self.output_dim = hidden_dim

    def _router_input(self, chart_x: torch.Tensor, context_x: torch.Tensor | None) -> torch.Tensor:
        if context_x is None or context_x.shape[-1] == 0:
            ctx_need = self.router[0].in_features - chart_x.shape[-1]
            context_part = torch.zeros((chart_x.shape[0], ctx_need), device=chart_x.device, dtype=chart_x.dtype)
        else:
            need = self.router[0].in_features - chart_x.shape[-1]
            if context_x.shape[-1] >= need:
                context_part = context_x[:, :need]
            else:
                context_part = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
        return torch.cat([chart_x, context_part], dim=-1)

    def _scale_gate_input(self, chunk_x: torch.Tensor, context_x: torch.Tensor | None, gate_net: nn.Sequential) -> torch.Tensor:
        if context_x is None or context_x.shape[-1] == 0:
            ctx_need = gate_net[0].in_features - chunk_x.shape[-1]
            context_part = torch.zeros((chunk_x.shape[0], ctx_need), device=chunk_x.device, dtype=chunk_x.dtype)
        else:
            need = gate_net[0].in_features - chunk_x.shape[-1]
            if context_x.shape[-1] >= need:
                context_part = context_x[:, :need]
            else:
                context_part = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
        return torch.cat([chunk_x, context_part], dim=-1)

    def _expert_input(self, rep_x: torch.Tensor, context_x: torch.Tensor | None, expert_head: nn.Sequential) -> torch.Tensor:
        need = expert_head[1].in_features - rep_x.shape[-1]
        if context_x is None or context_x.shape[-1] == 0:
            context_part = torch.zeros((rep_x.shape[0], need), device=rep_x.device, dtype=rep_x.dtype)
        else:
            if context_x.shape[-1] >= need:
                context_part = context_x[:, :need]
            else:
                context_part = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
        return torch.cat([rep_x, context_part], dim=-1)

    def forward_components(
        self,
        chart_x: torch.Tensor,
        context_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        chunks = torch.chunk(chart_x, self.num_scales, dim=-1)
        reps = []
        gate_vals = []
        expert_scores = []
        for proj, gate_net, expert_head, chunk in zip(self.proj, self.scale_gate, self.expert_head, chunks):
            rep = proj(chunk)
            gate = torch.sigmoid(gate_net(self._scale_gate_input(chunk, context_x, gate_net)))
            gated_rep = rep * gate
            reps.append(gated_rep)
            gate_vals.append(gate.squeeze(-1))
            expert_scores.append(expert_head(self._expert_input(gated_rep, context_x, expert_head)).squeeze(-1))
        stacked = torch.stack(reps, dim=1)
        expert_score_tensor = torch.stack(expert_scores, dim=1)
        logits = self.router(self._router_input(chart_x, context_x)) / self.router_temperature
        weights = torch.softmax(logits, dim=-1)
        fused = (stacked * weights.unsqueeze(-1)).sum(dim=1)
        horizon_points = torch.linspace(self.horizon_min, self.horizon_max, steps=self.num_scales, device=chart_x.device, dtype=weights.dtype).reshape(1, -1)
        predicted_horizon = (weights * horizon_points).sum(dim=-1)
        aux = {
            "chart_router_entropy": (-(weights * torch.log(weights.clamp_min(1e-8))).sum(dim=-1)),
            "chart_router_max_weight": weights.max(dim=-1).values,
            "chart_predicted_horizon": predicted_horizon,
            "chart_expert_score_mean": expert_score_tensor.mean(dim=-1),
        }
        for idx in range(self.num_scales):
            aux[f"chart_router_w{idx}"] = weights[:, idx]
            aux[f"chart_scale_gate_{idx}"] = gate_vals[idx]
            aux[f"chart_expert_score_{idx}"] = expert_score_tensor[:, idx]
        return fused, expert_score_tensor, weights, aux

    def forward_with_aux(self, chart_x: torch.Tensor, context_x: torch.Tensor | None = None) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        fused, _, _, aux = self.forward_components(chart_x, context_x)
        return fused, aux

    def forward(self, chart_x: torch.Tensor, context_x: torch.Tensor | None = None) -> torch.Tensor:
        fused, _ = self.forward_with_aux(chart_x, context_x)
        return fused


class MonotonicPreferenceGate(nn.Module):
    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.log_weight = nn.Parameter(torch.zeros(input_dim))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.nn.functional.softplus(self.log_weight)
        return torch.sigmoid((x * weights.reshape(1, -1)).sum(dim=-1, keepdim=True) + self.bias)


class ResidualRankDeepModel(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        price_backbone: nn.Module | None,
        context_dim: int,
        chart_dim: int,
        hidden_dim: int,
        dropout: float,
        multiscale_router_temperature: float = 0.7,
        multiscale_score_blend_weight: float = 1.0,
        multiscale_expert_train_blend_weight: float = 0.0,
        preference_train_blend_weight: float = 0.0,
        preference_switch_train_blend_weight: float = 0.0,
        preference_gate_mode: str = "free",
        defer_gate_mode: str = "free",
        defer_train_blend_weight: float = 0.0,
        basecorrector_enabled: bool = False,
        basecorrector_max_delta: float = 0.20,
        basecorrector_alpha_cap: float = 0.20,
        retrieval_gate_enabled: bool = False,
        retrieval_gate_max_delta: float = 0.20,
        local_reranker_enabled: bool = False,
        local_reranker_max_delta: float = 0.10,
        local_reranker_selector_enabled: bool = False,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.price_backbone = price_backbone
        self.multiscale_score_blend_weight = float(multiscale_score_blend_weight)
        self.multiscale_expert_train_blend_weight = float(multiscale_expert_train_blend_weight)
        self.preference_train_blend_weight = float(preference_train_blend_weight)
        self.preference_switch_train_blend_weight = float(preference_switch_train_blend_weight)
        self.preference_gate_mode = str(preference_gate_mode)
        self.defer_gate_mode = str(defer_gate_mode)
        self.defer_train_blend_weight = float(defer_train_blend_weight)
        self.basecorrector_enabled = bool(basecorrector_enabled)
        self.basecorrector_max_delta = float(basecorrector_max_delta)
        self.basecorrector_alpha_cap = float(basecorrector_alpha_cap)
        self.retrieval_gate_enabled = bool(retrieval_gate_enabled)
        self.retrieval_gate_max_delta = float(retrieval_gate_max_delta)
        self.local_reranker_enabled = bool(local_reranker_enabled)
        self.local_reranker_max_delta = float(local_reranker_max_delta)
        self.local_reranker_selector_enabled = bool(local_reranker_selector_enabled)
        self.chart_backbone = None
        self.multiscale_score_gate: nn.Module | None = None
        self.preference_gate_head: nn.Module | None = None
        self.defer_gate_head: nn.Module | None = None
        self.basecorrector_delta_head: nn.Module | None = None
        self.basecorrector_alpha_head: nn.Module | None = None
        self.retrieval_gate_head: nn.Module | None = None
        self.retrieval_delta_head: nn.Module | None = None
        self.retrieval_view_head: nn.Module | None = None
        self.local_reranker_head: nn.Module | None = None
        self.local_reranker_selector_head: nn.Module | None = None
        if chart_dim > 0:
            if backbone_name.startswith("counterfactual_case_encoder"):
                self.chart_backbone = CounterfactualCaseEncoder(
                    chart_dim,
                    hidden_dim,
                    dropout,
                    d_model=max(hidden_dim, 128),
                    n_heads=8 if max(hidden_dim, 128) >= 128 else 4,
                    n_layers=4,
                    d_ff=max(hidden_dim, 128) * 4,
                )
            elif backbone_name.startswith("multiscale_chart"):
                self.chart_backbone = MultiScaleChartBackbone(
                    chart_dim,
                    hidden_dim,
                    dropout,
                    context_dim=context_dim,
                    num_scales=int(_extract_num_scales(backbone_name)),
                    router_temperature=float(multiscale_router_temperature),
                    horizon_min=1.0,
                    horizon_max=10.0,
                )
            elif backbone_name.startswith("dynamic_chart"):
                self.chart_backbone = DynamicChartBackbone(
                    chart_dim,
                    hidden_dim,
                    dropout,
                    context_dim=context_dim,
                    horizon_min=1.0,
                    horizon_max=10.0,
                )
            else:
                self.chart_backbone = ChartOnlyBackbone(chart_dim, hidden_dim, dropout)
        self.context_mlp = FusionContextMLP(context_dim, hidden_dim, dropout) if context_dim > 0 else None
        fused_dim = 0
        if self.price_backbone is not None:
            fused_dim += int(getattr(self.price_backbone, "output_dim"))
        if self.chart_backbone is not None:
            fused_dim += int(self.chart_backbone.output_dim)
        if self.context_mlp is not None:
            fused_dim += int(self.context_mlp.output_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, max(hidden_dim // 2, 16)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(max(hidden_dim // 2, 16), 1),
        )
        if self.basecorrector_enabled:
            corr_in_dim = fused_dim + 4
            hidden_corr = max(hidden_dim // 2, 16)
            self.basecorrector_delta_head = nn.Sequential(
                nn.LayerNorm(corr_in_dim),
                nn.Linear(corr_in_dim, hidden_corr),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_corr, 1),
            )
            self.basecorrector_alpha_head = nn.Sequential(
                nn.LayerNorm(corr_in_dim),
                nn.Linear(corr_in_dim, hidden_corr),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_corr, 1),
            )
        if self.retrieval_gate_enabled:
            gate_in_dim = fused_dim + 4
            hidden_gate = max(hidden_dim // 2, 16)
            self.retrieval_gate_head = nn.Sequential(
                nn.LayerNorm(gate_in_dim),
                nn.Linear(gate_in_dim, hidden_gate),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_gate, 3),
            )
            self.retrieval_delta_head = nn.Sequential(
                nn.LayerNorm(gate_in_dim),
                nn.Linear(gate_in_dim, hidden_gate),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_gate, 1),
            )
            self.retrieval_view_head = nn.Sequential(
                nn.LayerNorm(gate_in_dim),
                nn.Linear(gate_in_dim, hidden_gate),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_gate, 3),
            )
        if self.local_reranker_enabled:
            rerank_in_dim = fused_dim + 4
            hidden_rerank = max(hidden_dim // 2, 16)
            self.local_reranker_head = nn.Sequential(
                nn.LayerNorm(rerank_in_dim),
                nn.Linear(rerank_in_dim, hidden_rerank),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_rerank, 1),
            )
            if self.local_reranker_selector_enabled:
                self.local_reranker_selector_head = nn.Sequential(
                    nn.LayerNorm(rerank_in_dim),
                    nn.Linear(rerank_in_dim, hidden_rerank),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_rerank, 1),
                )
        if backbone_name.startswith("multiscale_chart"):
            gate_in_dim = fused_dim + max(1, context_dim)
            self.multiscale_score_gate = nn.Sequential(
                nn.LayerNorm(gate_in_dim),
                nn.Linear(gate_in_dim, max(hidden_dim // 2, 8)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(max(hidden_dim // 2, 8), 1),
            )
            if self.preference_gate_mode == "monotonic":
                self.preference_gate_head = MonotonicPreferenceGate(4)
            else:
                self.preference_gate_head = nn.Sequential(
                    nn.LayerNorm(gate_in_dim + 4),
                    nn.Linear(gate_in_dim + 4, max(hidden_dim // 2, 8)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(max(hidden_dim // 2, 8), 1),
                )
            if self.defer_gate_mode == "monotonic":
                self.defer_gate_head = MonotonicPreferenceGate(4)
            else:
                self.defer_gate_head = nn.Sequential(
                    nn.LayerNorm(gate_in_dim + 4),
                    nn.Linear(gate_in_dim + 4, max(hidden_dim // 2, 8)),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(max(hidden_dim // 2, 8), 1),
                )

    def forward(
        self,
        price_x: torch.Tensor | None,
        context_x: torch.Tensor | None = None,
        chart_x: torch.Tensor | None = None,
        base_score_x: torch.Tensor | None = None,
    ) -> torch.Tensor:
        pred, _ = self.forward_with_aux(price_x, context_x, chart_x, base_score_x)
        return pred

    def forward_with_aux(
        self,
        price_x: torch.Tensor | None,
        context_x: torch.Tensor | None = None,
        chart_x: torch.Tensor | None = None,
        base_score_x: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        parts: list[torch.Tensor] = []
        aux: dict[str, torch.Tensor] = {}
        chart_router_weights: torch.Tensor | None = None
        chart_expert_scores: torch.Tensor | None = None
        if self.price_backbone is not None:
            if price_x is None:
                raise ValueError("price input is required for this backbone")
            if hasattr(self.price_backbone, "forward_with_aux"):
                price_part, price_aux = self.price_backbone.forward_with_aux(price_x, context_x)
                aux.update(price_aux)
                parts.append(price_part)
            else:
                try:
                    parts.append(self.price_backbone(price_x, context_x))
                except TypeError:
                    parts.append(self.price_backbone(price_x))
        if self.chart_backbone is not None:
            if chart_x is None:
                raise ValueError("chart input is required for chart backbone")
            if hasattr(self.chart_backbone, "forward_components"):
                chart_part, chart_expert_scores, chart_router_weights, chart_aux = self.chart_backbone.forward_components(chart_x, context_x)
                aux.update(chart_aux)
                parts.append(chart_part)
            elif hasattr(self.chart_backbone, "forward_with_aux"):
                chart_part, chart_aux = self.chart_backbone.forward_with_aux(chart_x, context_x)
                aux.update(chart_aux)
                parts.append(chart_part)
            else:
                parts.append(self.chart_backbone(chart_x))
        if self.context_mlp is not None:
            if context_x is None:
                raise ValueError("context input is required when context features are enabled")
            parts.append(self.context_mlp(context_x))
        fused = torch.cat(parts, dim=-1)
        if self.local_reranker_enabled:
            if base_score_x is None:
                raise ValueError("base score input is required for local reranker")
            base_flat = base_score_x.reshape(-1)
            base_abs = base_flat.abs()
            if base_flat.numel() > 1:
                centered = base_flat - base_flat.mean()
                scaled = centered / base_flat.std(unbiased=False).clamp_min(1e-4)
            else:
                scaled = base_flat
            rerank_features = torch.stack(
                [
                    base_flat,
                    base_abs,
                    torch.tanh(2.0 * base_flat),
                    torch.tanh(scaled),
                ],
                dim=-1,
            )
            rerank_input = torch.cat([fused, rerank_features], dim=-1)
            rerank_raw = self.local_reranker_head(rerank_input).squeeze(-1)
            rerank_delta = self.local_reranker_max_delta * torch.tanh(rerank_raw)
            selector_prob = torch.ones_like(rerank_delta)
            if self.local_reranker_selector_head is not None:
                selector_raw = self.local_reranker_selector_head(rerank_input).squeeze(-1)
                selector_prob = torch.sigmoid(selector_raw)
                aux["local_reranker_selector_raw"] = selector_raw
            final_score = base_flat + selector_prob * rerank_delta
            aux["local_reranker_raw"] = rerank_raw
            aux["local_reranker_delta"] = rerank_delta
            aux["local_reranker_selector_prob"] = selector_prob
            aux["local_reranker_base_score"] = base_flat
            aux["local_reranker_final_score"] = final_score
            return final_score, aux
        if self.basecorrector_enabled:
            if base_score_x is None:
                raise ValueError("base score input is required for basecorrector")
            base_flat = base_score_x.reshape(-1)
            base_abs = base_flat.abs()
            if base_flat.numel() > 1:
                centered = base_flat - base_flat.mean()
                scaled = centered / base_flat.std(unbiased=False).clamp_min(1e-4)
            else:
                scaled = base_flat
            base_features = torch.stack(
                [
                    base_flat,
                    base_abs,
                    torch.tanh(2.0 * base_flat),
                    torch.tanh(scaled),
                ],
                dim=-1,
            )
            corr_input = torch.cat([fused, base_features], dim=-1)
            delta_raw = self.basecorrector_delta_head(corr_input).squeeze(-1)
            alpha_raw = torch.sigmoid(self.basecorrector_alpha_head(corr_input)).squeeze(-1)
            alpha = self.basecorrector_alpha_cap * alpha_raw
            delta = self.basecorrector_max_delta * torch.tanh(delta_raw)
            final_score = base_flat + alpha * delta
            aux["basecorrector_alpha"] = alpha
            aux["basecorrector_alpha_raw"] = alpha_raw
            aux["basecorrector_delta_raw"] = delta_raw
            aux["basecorrector_delta"] = delta
            aux["basecorrector_base_score"] = base_flat
            aux["basecorrector_final_score"] = final_score
            return final_score, aux
        if self.retrieval_gate_enabled:
            if base_score_x is None:
                raise ValueError("base score input is required for retrieval gate")
            base_flat = base_score_x.reshape(-1)
            base_abs = base_flat.abs()
            if base_flat.numel() > 1:
                centered = base_flat - base_flat.mean()
                scaled = centered / base_flat.std(unbiased=False).clamp_min(1e-4)
            else:
                scaled = base_flat
            retrieval_features = torch.stack(
                [
                    base_flat,
                    base_abs,
                    torch.tanh(2.0 * base_flat),
                    torch.tanh(scaled),
                ],
                dim=-1,
            )
            gate_input = torch.cat([fused, retrieval_features], dim=-1)
            gate_logits = self.retrieval_gate_head(gate_input)
            gate_probs = torch.softmax(gate_logits, dim=-1)
            delta_raw = self.retrieval_delta_head(gate_input).squeeze(-1)
            view_logits = self.retrieval_view_head(gate_input)
            view_weights = torch.softmax(view_logits, dim=-1)
            delta = self.retrieval_gate_max_delta * torch.tanh(delta_raw)
            retrieve_prob = gate_probs[:, 0]
            abstain_prob = gate_probs[:, 1]
            base_only_prob = gate_probs[:, 2]
            if {"cf_case_support_score", "cf_case_contradict_score", "cf_case_control_score"}.issubset(aux):
                support = aux["cf_case_support_score"]
                contradict = aux["cf_case_contradict_score"]
                control = aux["cf_case_control_score"]
            else:
                if context_x is None or context_x.shape[-1] < 3:
                    support = torch.zeros_like(base_flat)
                    contradict = torch.zeros_like(base_flat)
                    control = torch.zeros_like(base_flat)
                else:
                    support = context_x[:, 0]
                    contradict = context_x[:, 4] if context_x.shape[-1] > 4 else torch.zeros_like(base_flat)
                    control = context_x[:, 8] if context_x.shape[-1] > 8 else torch.zeros_like(base_flat)
            view_signal = (
                view_weights[:, 0] * support
                + view_weights[:, 1] * contradict
                + view_weights[:, 2] * control
            )
            gated_delta = retrieve_prob * delta * torch.tanh(view_signal)
            final_score = base_flat + (1.0 - abstain_prob) * gated_delta
            aux["retrieval_gate_logits"] = gate_logits
            aux["retrieval_gate_probs"] = gate_probs
            aux["retrieval_view_weights"] = view_weights
            aux["retrieval_delta"] = delta
            aux["retrieval_view_signal"] = view_signal
            aux["retrieval_gate_final_score"] = final_score
            aux["retrieval_retrieve_prob"] = retrieve_prob
            aux["retrieval_abstain_prob"] = abstain_prob
            aux["retrieval_base_only_prob"] = base_only_prob
            return final_score, aux
        pred = self.head(fused).squeeze(-1)
        if chart_router_weights is not None and chart_expert_scores is not None:
            chart_score = (chart_router_weights * chart_expert_scores).sum(dim=-1)
            if chart_score.numel() > 1:
                chart_score_norm = torch.tanh(
                    (chart_score - chart_score.mean()) / chart_score.std(unbiased=False).clamp_min(1e-4)
                )
            else:
                chart_score_norm = chart_score
            if self.multiscale_score_gate is not None:
                if context_x is None or context_x.shape[-1] == 0:
                    gate_ctx = fused.new_zeros((fused.shape[0], max(1, self.multiscale_score_gate[1].in_features - fused.shape[-1])))
                else:
                    need = self.multiscale_score_gate[1].in_features - fused.shape[-1]
                    if context_x.shape[-1] >= need:
                        gate_ctx = context_x[:, :need]
                    else:
                        gate_ctx = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
                score_gate = torch.sigmoid(self.multiscale_score_gate(torch.cat([fused, gate_ctx], dim=-1))).squeeze(-1)
            else:
                score_gate = torch.ones_like(chart_score)
            if self.multiscale_score_blend_weight != 0.0:
                pred = pred + self.multiscale_score_blend_weight * score_gate * chart_score_norm
            if self.multiscale_expert_train_blend_weight != 0.0:
                pred = pred + self.multiscale_expert_train_blend_weight * chart_score_norm
            if self.preference_gate_head is not None:
                pref_stats = torch.stack(
                    [
                        chart_score_norm,
                        score_gate,
                        chart_router_weights.max(dim=-1).values,
                        -(chart_router_weights * torch.log(chart_router_weights.clamp_min(1e-8))).sum(dim=-1),
                    ],
                    dim=-1,
                )
                if self.preference_gate_mode == "monotonic":
                    pref_entropy = pref_stats[:, 3]
                    pref_input = torch.stack(
                        [
                            pref_stats[:, 2].clamp(0.0, 1.0),
                            (1.0 - pref_entropy / np.log(3.0)).clamp(0.0, 1.0),
                            score_gate.clamp(0.0, 1.0),
                            torch.sigmoid(chart_score_norm),
                        ],
                        dim=-1,
                    )
                    preference_gate = self.preference_gate_head(pref_input).squeeze(-1)
                else:
                    if context_x is None or context_x.shape[-1] == 0:
                        pref_ctx = fused.new_zeros((fused.shape[0], max(1, self.preference_gate_head[1].in_features - fused.shape[-1] - 4)))
                    else:
                        need = self.preference_gate_head[1].in_features - fused.shape[-1] - 4
                        if context_x.shape[-1] >= need:
                            pref_ctx = context_x[:, :need]
                        else:
                            pref_ctx = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
                    pref_input = torch.cat([fused, pref_ctx, pref_stats], dim=-1)
                    preference_gate = torch.sigmoid(self.preference_gate_head(pref_input)).squeeze(-1)
                if self.preference_train_blend_weight != 0.0:
                    pred = pred + self.preference_train_blend_weight * preference_gate * chart_score_norm
                if self.preference_switch_train_blend_weight != 0.0:
                    switch_hard = (preference_gate >= 0.5).to(chart_score_norm.dtype)
                    switch_st = switch_hard - preference_gate.detach() + preference_gate
                    pred = pred + self.preference_switch_train_blend_weight * switch_st * chart_score_norm
                aux["preference_gate"] = preference_gate
                aux["preference_switch"] = (preference_gate >= 0.5).to(chart_score_norm.dtype)
            if self.defer_gate_head is not None:
                defer_stats = torch.stack(
                    [
                        chart_router_weights.max(dim=-1).values,
                        (1.0 - (-(chart_router_weights * torch.log(chart_router_weights.clamp_min(1e-8))).sum(dim=-1) / np.log(chart_router_weights.shape[-1]))).clamp(0.0, 1.0),
                        score_gate.clamp(0.0, 1.0),
                        torch.sigmoid(chart_score_norm),
                    ],
                    dim=-1,
                )
                if self.defer_gate_mode == "monotonic":
                    defer_gate = self.defer_gate_head(defer_stats).squeeze(-1)
                else:
                    if context_x is None or context_x.shape[-1] == 0:
                        defer_ctx = fused.new_zeros((fused.shape[0], max(1, self.defer_gate_head[1].in_features - fused.shape[-1] - 4)))
                    else:
                        need = self.defer_gate_head[1].in_features - fused.shape[-1] - 4
                        if context_x.shape[-1] >= need:
                            defer_ctx = context_x[:, :need]
                        else:
                            defer_ctx = torch.nn.functional.pad(context_x, (0, need - context_x.shape[-1]))
                    defer_input = torch.cat([fused, defer_ctx, defer_stats], dim=-1)
                    defer_gate = torch.sigmoid(self.defer_gate_head(defer_input)).squeeze(-1)
                if self.defer_train_blend_weight != 0.0:
                    pred = pred + self.defer_train_blend_weight * defer_gate * chart_score_norm
                aux["defer_gate"] = defer_gate
            aux["chart_score_router_output"] = chart_score
            aux["chart_score_router_output_norm"] = chart_score_norm
            aux["chart_score_gate"] = score_gate
        return pred, aux


def _extract_num_scales(backbone_name: str) -> int:
    if "multiscale_chart" not in backbone_name:
        return 1
    if "_3s" in backbone_name:
        return 3
    return 3


def _fmt(path: str, horizon: int, universe: str = "csi300") -> Path:
    return Path(path.format(h=horizon, universe=universe))


def _optional_fmt(path: str | None, horizon: int, universe: str = "csi300") -> Path | None:
    if not path:
        return None
    return _fmt(path, horizon, universe)


def _load_counterfactual_case_token_cache(path: Path) -> pd.DataFrame:
    if path.is_dir():
        shards = sorted(p for p in path.glob("*.parquet") if p.is_file())
        if not shards:
            raise FileNotFoundError(f"no parquet shards found in {path}")
        frames = [pd.read_parquet(shard) for shard in shards]
        out = pd.concat(frames, ignore_index=True) if len(frames) > 1 else frames[0]
    else:
        out = pd.read_parquet(path)
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    out["instrument"] = out["instrument"].astype(str)
    return out


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def require_cuda_device(cfg: dict[str, Any]) -> str:
    requested = str(cfg.get("device", "cuda"))
    if not requested.startswith("cuda"):
        raise RuntimeError("Residual Rank TCN experiments are CUDA-only")
    if torch is None or not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return "cuda"


def _configure_cuda_runtime(rr_cfg: dict[str, Any]) -> None:
    if torch is None or not torch.cuda.is_available():
        return
    if bool(rr_cfg.get("throughput_mode", True)):
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision(str(rr_cfg.get("float32_matmul_precision", "high")))
        except Exception:
            pass


def _deep_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    deep = dict(cfg.get("residual_rank_deep", {}))
    legacy = dict(cfg.get("residual_rank_tcn", {}))
    merged = dict(legacy)
    merged.update(deep)
    merged.setdefault("backbone", legacy.get("model", "tcn"))
    merged.setdefault("context_features", "price_only")
    merged.setdefault("curriculum", "plain")
    merged.setdefault("data_recipe", {})
    return merged


def _data_recipe_cfg(rr_cfg: dict[str, Any]) -> dict[str, Any]:
    recipe = dict(rr_cfg.get("data_recipe", {}) or {})
    recipe.setdefault("name", "base")
    recipe.setdefault("context_recipe", recipe["name"])
    recipe.setdefault("include_event_meta", recipe["name"] == "eventmeta")
    recipe.setdefault("quality_gate", {})
    recipe["quality_gate"].setdefault("enabled", recipe["name"] == "quality_gated")
    recipe["quality_gate"].setdefault("threshold", 0.35)
    recipe["quality_gate"].setdefault("fallback_recipe", "compact")
    return recipe


def _load_feature_frame(cfg: dict[str, Any], universe: str) -> tuple[pd.DataFrame, list[str]]:
    path = Path(cfg["paths"].get("price_features", "data/processed/alpha158_like_{universe}.parquet").format(universe=universe))
    df = pd.read_parquet(path).copy()
    df["datetime"] = pd.to_datetime(df["datetime"]).dt.normalize()
    df["instrument"] = df["instrument"].astype(str)
    excluded = {"datetime", "instrument"}
    excluded |= {c for c in df.columns if c.startswith("target_")}
    feature_cols = [c for c in df.columns if c not in excluded]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    out = df[["datetime", "instrument"] + feature_cols].drop_duplicates(["datetime", "instrument"], keep="last")
    return out, feature_cols


def add_rank_targets(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["target_rank"] = out.groupby("datetime")["target"].rank(method="average", pct=True) * 2.0 - 1.0
    out["qlib_rank_score"] = out.groupby("datetime")["base_pred"].transform(daily_rank_score)
    out["residual_rank_target"] = out["target_rank"] - out["qlib_rank_score"]
    return out


def add_multi_horizon_rank_targets(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = df.copy()
    for h in horizons:
        target_col = f"target_h{h}"
        if target_col not in out.columns:
            continue
        target_rank_col = f"target_rank_h{h}"
        residual_col = f"residual_rank_target_h{h}"
        out[target_rank_col] = out.groupby("datetime")[target_col].rank(method="average", pct=True) * 2.0 - 1.0
        out[residual_col] = out[target_rank_col] - out["qlib_rank_score"]
    return out


def derive_sample_quality(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    conf = pd.to_numeric(out["memory_confidence"], errors="coerce").fillna(0.0).clip(0.0, 1.0) if "memory_confidence" in out.columns else pd.Series(0.0, index=out.index)
    tstat = pd.to_numeric(out["residual_tstat"], errors="coerce").fillna(0.0).abs() if "residual_tstat" in out.columns else pd.Series(0.0, index=out.index)
    matches = pd.to_numeric(out["n_matches"], errors="coerce").fillna(0.0).clip(lower=0.0) if "n_matches" in out.columns else pd.Series(0.0, index=out.index)
    event_strength = pd.to_numeric(out["event_score"], errors="coerce").fillna(0.0).abs() if "event_score" in out.columns else pd.Series(0.0, index=out.index)
    score = (
        0.35 * conf
        + 0.25 * np.tanh(tstat / 3.0)
        + 0.20 * np.tanh(matches / 5.0)
        + 0.20 * np.tanh(event_strength)
    ).clip(0.0, 1.0)
    out["sample_quality_score"] = score.astype(float)
    out["quality_tier"] = pd.cut(
        out["sample_quality_score"],
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["low", "mid", "high"],
    ).astype(str)
    return out


def _add_event_meta_features(panel: pd.DataFrame) -> pd.DataFrame:
    out = panel.copy()
    if "event_type" in out.columns:
        for value in sorted(out["event_type"].fillna("unknown").astype(str).unique()):
            safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"
            out[f"event_type__{safe}"] = out["event_type"].fillna("unknown").astype(str).eq(value).astype(float)
    if "impact_direction" in out.columns:
        for value in sorted(out["impact_direction"].fillna("unknown").astype(str).unique()):
            safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"
            out[f"impact_direction__{safe}"] = out["impact_direction"].fillna("unknown").astype(str).eq(value).astype(float)
    if "impact_horizon" in out.columns:
        for value in sorted(out["impact_horizon"].fillna("unknown").astype(str).unique()):
            safe = "".join(ch.lower() if ch.isalnum() else "_" for ch in value).strip("_") or "unknown"
            out[f"impact_horizon__{safe}"] = out["impact_horizon"].fillna("unknown").astype(str).eq(value).astype(float)
    return out


def _signed_consistency(values: list[float]) -> float:
    if not values:
        return 0.0
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    return float(abs(np.sign(arr).mean()))


def _cosine_sim_matrix(memory: np.ndarray, query: np.ndarray) -> np.ndarray:
    if memory.size == 0 or query.size == 0:
        return np.zeros((query.shape[0], memory.shape[0] if memory.ndim == 2 else 0), dtype=float)
    mem_norm = np.linalg.norm(memory, axis=1)
    qry_norm = np.linalg.norm(query, axis=1)
    denom = np.outer(qry_norm, mem_norm)
    out = np.zeros((query.shape[0], memory.shape[0]), dtype=float)
    valid = denom > 1e-9
    if valid.any():
        out[valid] = (query @ memory.T)[valid] / denom[valid]
    return np.clip(out, -1.0, 1.0)


def _counterfactual_topk_stats(
    memory_vecs: np.ndarray,
    memory_residuals: np.ndarray,
    query_vecs: np.ndarray,
    *,
    top_k: int,
    effect_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_query = query_vecs.shape[0]
    if memory_vecs.size == 0 or memory_residuals.size == 0 or n_query == 0:
        zeros = np.zeros(n_query, dtype=float)
        return zeros, zeros, zeros, zeros
    sims = _cosine_sim_matrix(memory_vecs, query_vecs)
    k = min(max(1, int(top_k)), memory_vecs.shape[0])
    idx = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
    top_sims = np.take_along_axis(sims, idx, axis=1)
    top_res = memory_residuals[idx]
    weights = np.clip(top_sims, 0.0, None)
    fallback = weights.sum(axis=1, keepdims=True) <= 1e-12
    weights = np.where(fallback, 1.0, weights)
    norm = weights / np.clip(weights.sum(axis=1, keepdims=True), 1e-12, None)
    mean_val = (top_res * norm).sum(axis=1)
    sign_consistency = np.abs((np.sign(top_res) * norm).sum(axis=1))
    signal = np.clip(np.tanh(mean_val / max(effect_scale, 1e-6)) * sign_consistency, -1.0, 1.0)
    confidence = np.clip(np.tanh(np.minimum(k, memory_vecs.shape[0]) / 20.0) * sign_consistency * np.clip(top_sims.mean(axis=1), 0.0, 1.0), 0.0, 1.0)
    n_eff = np.full(n_query, float(k), dtype=float)
    return signal, confidence, mean_val, n_eff


def _counterfactual_feature_columns(panel: pd.DataFrame, feature_cols: list[str] | None) -> list[str]:
    preferred = [
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "vol_20",
        "rsi",
        "close_over_ma_5",
        "close_over_ma_20",
        "macd",
        "macd_hist",
        "high_low_range",
    ]
    cols = [c for c in preferred if c in panel.columns]
    if cols:
        return cols
    feature_cols = feature_cols or []
    numeric = [c for c in feature_cols if c in panel.columns]
    return numeric[: min(len(numeric), 12)]


def _add_counterfactual_memory_features(panel: pd.DataFrame, feature_cols: list[str] | None = None, top_k: int = 20) -> pd.DataFrame:
    out = panel.copy()
    required = {"datetime", "target", "base_pred", "event_type", "impact_direction"}
    if not required.issubset(out.columns):
        for col in [
            "cf_support_signal", "cf_support_confidence", "cf_support_mean_return", "cf_support_n",
            "cf_contradict_signal", "cf_contradict_confidence", "cf_contradict_mean_return", "cf_contradict_n",
            "cf_control_signal", "cf_control_confidence", "cf_control_mean_return", "cf_control_n",
            "cf_support_margin", "cf_contradiction_gap", "cf_event_incremental", "cf_combined_signal", "cf_combined_confidence",
        ]:
            out[col] = 0.0
        return out
    key_cols = _counterfactual_feature_columns(out, feature_cols)
    if not key_cols:
        for col in [
            "cf_support_signal", "cf_support_confidence", "cf_support_mean_return", "cf_support_n",
            "cf_contradict_signal", "cf_contradict_confidence", "cf_contradict_mean_return", "cf_contradict_n",
            "cf_control_signal", "cf_control_confidence", "cf_control_mean_return", "cf_control_n",
            "cf_support_margin", "cf_contradiction_gap", "cf_event_incremental", "cf_combined_signal", "cf_combined_confidence",
        ]:
            out[col] = 0.0
        return out
    out["datetime"] = pd.to_datetime(out["datetime"], errors="coerce").dt.normalize()
    residual = pd.to_numeric(out["target"], errors="coerce") - pd.to_numeric(out["base_pred"], errors="coerce")
    out["_cf_residual"] = residual.fillna(0.0)
    key_frame = out[key_cols].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    key_mat = key_frame.to_numpy(dtype=float)
    col_std = key_mat.std(axis=0)
    col_std = np.where(col_std < 1e-6, 1.0, col_std)
    key_mat = key_mat / col_std.reshape(1, -1)
    effect_scale = float(np.nanstd(out["_cf_residual"].to_numpy(dtype=float)))
    if not np.isfinite(effect_scale) or effect_scale < 1e-6:
        effect_scale = 0.01
    support_signal = np.zeros(len(out), dtype=float)
    support_conf = np.zeros(len(out), dtype=float)
    support_mean = np.zeros(len(out), dtype=float)
    support_n = np.zeros(len(out), dtype=float)
    contradict_signal = np.zeros(len(out), dtype=float)
    contradict_conf = np.zeros(len(out), dtype=float)
    contradict_mean = np.zeros(len(out), dtype=float)
    contradict_n = np.zeros(len(out), dtype=float)
    control_signal = np.zeros(len(out), dtype=float)
    control_conf = np.zeros(len(out), dtype=float)
    control_mean = np.zeros(len(out), dtype=float)
    control_n = np.zeros(len(out), dtype=float)

    memory_mask = np.zeros(len(out), dtype=bool)
    event_type_arr = out["event_type"].fillna("unknown").astype(str).to_numpy()
    impact_dir_arr = out["impact_direction"].fillna("unknown").astype(str).to_numpy()
    for dt in sorted(out["datetime"].dropna().unique().tolist()):
        day_mask = out["datetime"].eq(pd.Timestamp(dt))
        day_idx = np.flatnonzero(day_mask.to_numpy())
        if memory_mask.any():
            q_vecs = key_mat[day_idx]
            q_types = event_type_arr[day_idx]
            q_dirs = impact_dir_arr[day_idx]
            mem_vecs = key_mat[memory_mask]
            mem_res = out.loc[memory_mask, "_cf_residual"].to_numpy(dtype=float)
            mem_types = event_type_arr[memory_mask]
            mem_dirs = impact_dir_arr[memory_mask]
            for pos, idx in enumerate(day_idx):
                q_type = q_types[pos]
                q_dir = q_dirs[pos]
                support_sel = (mem_types == q_type) & (mem_dirs == q_dir)
                contradict_sel = (mem_types == q_type) & (mem_dirs != q_dir)
                control_sel = mem_types != q_type
                s_sig, s_conf, s_mean, s_n = _counterfactual_topk_stats(
                    mem_vecs[support_sel],
                    mem_res[support_sel],
                    q_vecs[pos : pos + 1],
                    top_k=top_k,
                    effect_scale=effect_scale,
                )
                c_sig, c_conf, c_mean, c_n = _counterfactual_topk_stats(
                    mem_vecs[contradict_sel],
                    mem_res[contradict_sel],
                    q_vecs[pos : pos + 1],
                    top_k=top_k,
                    effect_scale=effect_scale,
                )
                ctl_sig, ctl_conf, ctl_mean, ctl_n = _counterfactual_topk_stats(
                    mem_vecs[control_sel],
                    mem_res[control_sel],
                    q_vecs[pos : pos + 1],
                    top_k=top_k,
                    effect_scale=effect_scale,
                )
                support_signal[idx], support_conf[idx], support_mean[idx], support_n[idx] = s_sig[0], s_conf[0], s_mean[0], s_n[0]
                contradict_signal[idx], contradict_conf[idx], contradict_mean[idx], contradict_n[idx] = c_sig[0], c_conf[0], c_mean[0], c_n[0]
                control_signal[idx], control_conf[idx], control_mean[idx], control_n[idx] = ctl_sig[0], ctl_conf[0], ctl_mean[0], ctl_n[0]
        memory_mask[day_idx] = True

    out["cf_support_signal"] = support_signal
    out["cf_support_confidence"] = support_conf
    out["cf_support_mean_return"] = support_mean
    out["cf_support_n"] = support_n
    out["cf_contradict_signal"] = contradict_signal
    out["cf_contradict_confidence"] = contradict_conf
    out["cf_contradict_mean_return"] = contradict_mean
    out["cf_contradict_n"] = contradict_n
    out["cf_control_signal"] = control_signal
    out["cf_control_confidence"] = control_conf
    out["cf_control_mean_return"] = control_mean
    out["cf_control_n"] = control_n
    out["cf_support_margin"] = out["cf_support_signal"] * out["cf_support_confidence"] - out["cf_contradict_signal"] * out["cf_contradict_confidence"]
    out["cf_contradiction_gap"] = out["cf_support_mean_return"] - out["cf_contradict_mean_return"]
    out["cf_event_incremental"] = out["cf_support_mean_return"] - out["cf_control_mean_return"]
    out["cf_combined_signal"] = (
        out["cf_support_signal"] * out["cf_support_confidence"]
        - 0.5 * out["cf_contradict_signal"] * out["cf_contradict_confidence"]
        - 0.5 * out["cf_control_signal"] * out["cf_control_confidence"]
    ).clip(-1.0, 1.0)
    out["cf_combined_confidence"] = (
        out["cf_support_confidence"] + out["cf_contradict_confidence"] + out["cf_control_confidence"]
    ).div(3.0).clip(0.0, 1.0)
    return out.drop(columns=["_cf_residual"], errors="ignore")


def _infer_context_columns(panel: pd.DataFrame, mode: str) -> list[str]:
    if mode == "price_only":
        return []
    base_candidates = [
        "memory_residual",
        "memory_confidence",
        "mean_similarity",
        "n_matches",
        "residual_tstat",
        "residual_effective_n",
        "event_score",
        "event_confidence",
        "retrieval_quality",
        "ranker_event_score",
    ]
    compact_candidates = [
        "memory_confidence",
        "n_matches",
        "residual_tstat",
        "retrieval_quality",
        "ranker_event_score",
    ]
    counterfactual_candidates = [
        "cf_support_signal",
        "cf_support_confidence",
        "cf_support_mean_return",
        "cf_support_n",
        "cf_contradict_signal",
        "cf_contradict_confidence",
        "cf_contradict_mean_return",
        "cf_contradict_n",
        "cf_control_signal",
        "cf_control_confidence",
        "cf_control_mean_return",
        "cf_control_n",
        "cf_support_margin",
        "cf_contradiction_gap",
        "cf_event_incremental",
        "cf_combined_signal",
        "cf_combined_confidence",
    ]
    case_token_cols = [c for c in panel.columns if c.startswith("cf_case_")]
    case_proto_cols = [c for c in panel.columns if c.startswith("cf_proto_")]
    eventmeta_cols = [c for c in panel.columns if c.startswith("event_type__") or c.startswith("impact_direction__") or c.startswith("impact_horizon__")]
    cols = [c for c in base_candidates if c in panel.columns]
    if mode in {"event_memory", "event_memory_curriculum"}:
        return cols
    if mode == "event_memory_compact":
        return [c for c in compact_candidates if c in panel.columns]
    if mode == "event_memory_eventmeta":
        return [c for c in compact_candidates if c in panel.columns] + eventmeta_cols
    if mode == "counterfactual_event_memory":
        return [c for c in compact_candidates if c in panel.columns] + [c for c in counterfactual_candidates if c in panel.columns]
    if mode == "counterfactual_event_memory_eventmeta":
        return [c for c in compact_candidates if c in panel.columns] + [c for c in counterfactual_candidates if c in panel.columns] + eventmeta_cols
    if mode == "counterfactual_case_tokens":
        return [c for c in compact_candidates if c in panel.columns] + case_token_cols
    if mode == "counterfactual_case_tokens_eventmeta":
        return [c for c in compact_candidates if c in panel.columns] + case_token_cols + eventmeta_cols
    if mode == "counterfactual_case_proto":
        return [c for c in compact_candidates if c in panel.columns] + case_proto_cols
    if mode == "counterfactual_case_proto_eventmeta":
        return [c for c in compact_candidates if c in panel.columns] + case_proto_cols + eventmeta_cols
    if mode == "event_memory_quality_gated":
        gated = [c for c in compact_candidates if c in panel.columns]
        if "sample_quality_score" in panel.columns:
            gated = gated + ["sample_quality_score"]
        return gated
    if isinstance(mode, str) and mode.startswith("custom:"):
        requested = [c.strip() for c in mode.split(":", 1)[1].split(",") if c.strip()]
        return [c for c in requested if c in panel.columns]
    return cols


def build_panel(cfg: dict[str, Any], horizon: int, universe: str = "csi300") -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    raw = load_prediction(_fmt(cfg["paths"]["calibration_prediction_template"], horizon, universe), horizon)
    if "qlib_pred" not in raw.columns:
        raw["qlib_pred"] = raw["y_pred"]
    base = raw[["datetime", "instrument", "target", "qlib_pred"]].rename(columns={"qlib_pred": "base_pred"})
    panel = raw.drop(columns=["target"], errors="ignore").merge(base, on=["datetime", "instrument"], how="inner")
    panel = add_scope_columns(add_derived_features(panel))
    panel = add_rank_targets(panel)
    rr_cfg = _deep_cfg(cfg)
    aux_horizons = [int(h) for h in rr_cfg.get("auxiliary_horizons", []) if int(h) != int(horizon)]
    if aux_horizons:
        for aux_h in aux_horizons:
            aux_raw = load_prediction(_fmt(cfg["paths"]["calibration_prediction_template"], aux_h, universe), aux_h)
            aux_target = aux_raw[["datetime", "instrument", "target"]].rename(columns={"target": f"target_h{aux_h}"})
            panel = panel.merge(aux_target, on=["datetime", "instrument"], how="left")
        panel = add_multi_horizon_rank_targets(panel, aux_horizons)
    panel = derive_sample_quality(panel)
    if str(rr_cfg.get("context_features", "")).startswith("counterfactual_event_memory"):
        panel = _add_counterfactual_memory_features(panel)
    recipe_cfg = _data_recipe_cfg(rr_cfg)
    if "counterfactual_case_tokens" in str(rr_cfg.get("context_features", "")):
        token_frame_path = (
            _optional_fmt(cfg.get("paths", {}).get("counterfactual_case_token_path"), horizon, universe)
            or _optional_fmt(cfg.get("paths", {}).get("counterfactual_case_token_template"), horizon, universe)
        )
        if token_frame_path is not None and token_frame_path.exists():
            token_frame = _load_counterfactual_case_token_cache(token_frame_path)
            log.info("counterfactual_case_token_cache_loaded path=%s rows=%s cols=%s", token_frame_path, len(token_frame), len(token_frame.columns))
        else:
            token_keys = default_counterfactual_feature_columns(panel, [])
            learned_retriever = None
            if bool(rr_cfg.get("learned_counterfactual_retrieval", False)):
                learned_retriever = train_panel_learned_retriever(
                    panel,
                    key_cols=token_keys,
                    horizon=horizon,
                    max_queries=int(rr_cfg.get("learned_counterfactual_max_queries", 2000)),
                    candidates_per_query=int(rr_cfg.get("learned_counterfactual_candidates_per_query", 32)),
                    model_type=str(rr_cfg.get("learned_counterfactual_model_type", "ranker")),
                )
            token_frame = build_counterfactual_case_token_frame(
                panel,
                key_cols=token_keys,
                horizon=horizon,
                top_k=int(rr_cfg.get("counterfactual_case_top_k", 8)),
                learned_retriever=learned_retriever,
            )
        panel = panel.merge(token_frame, on=["datetime", "instrument"], how="left")
        if "counterfactual_case_proto" in str(rr_cfg.get("context_features", "")):
            proto_frame = build_counterfactual_case_prototype_features(
                token_frame,
                top_k=int(rr_cfg.get("counterfactual_case_top_k", 8)),
            )
            panel = panel.merge(proto_frame, on=["datetime", "instrument"], how="left")
    if bool(recipe_cfg.get("include_event_meta", False)):
        panel = _add_event_meta_features(panel)
    chart_cfg = rr_cfg.get("chart_encoder", {})
    if bool(chart_cfg.get("enabled", False)):
        emb_path_tmpl = cfg.get("paths", {}).get("chart_embeddings_template")
        if emb_path_tmpl:
            backbone_name = str(rr_cfg.get("backbone", ""))
            if backbone_name.startswith("multiscale_chart"):
                candle_scales = [int(x) for x in rr_cfg.get("multiscale_chart_candles", [10, 30, 60])]
                merged_any = False
                for candles in candle_scales:
                    emb_path = Path(str(emb_path_tmpl).format(h=horizon, universe=universe)).with_name(
                        Path(str(emb_path_tmpl).format(h=horizon, universe=universe)).name.replace(f"_h{horizon}", f"_c{candles}_h{horizon}")
                    )
                    if not emb_path.exists():
                        raise FileNotFoundError(f"multi-scale chart embeddings missing for candles={candles}: {emb_path}")
                    embeddings = pd.read_parquet(emb_path)
                    panel = merge_chart_embeddings(panel, embeddings, horizon=horizon, prefix=f"chart_c{candles}_")
                    merged_any = True
                if merged_any:
                    source_cols = [f"chart_c{c}_chart_embedding_source" for c in candle_scales if f"chart_c{c}_chart_embedding_source" in panel.columns]
                    avail_cols = [f"chart_c{c}_chart_available" for c in candle_scales if f"chart_c{c}_chart_available" in panel.columns]
                    panel["chart_embedding_source"] = panel[source_cols].bfill(axis=1).iloc[:, 0] if source_cols else "none"
                    panel["chart_available"] = panel[avail_cols].all(axis=1) if avail_cols else False
            else:
                emb_path = _fmt(str(emb_path_tmpl), horizon, universe)
                if emb_path.exists():
                    embeddings = pd.read_parquet(emb_path)
                    panel = merge_chart_embeddings(panel, embeddings, horizon=horizon)
                elif str(rr_cfg.get("backbone", "")) in {"chart_encoder", "vlm_chart_event_memory", "dynamic_chart_encoder"}:
                    raise FileNotFoundError(f"chart embeddings required for backbone={rr_cfg.get('backbone')} but missing: {emb_path}")
    features, feature_cols = _load_feature_frame(cfg, universe)
    panel = panel.merge(features, on=["datetime", "instrument"], how="inner")
    context_cols = _infer_context_columns(panel, str(rr_cfg.get("context_features", "price_only")))
    backbone_name = str(rr_cfg.get("backbone", ""))
    if backbone_name.startswith("counterfactual_case_encoder"):
        chart_cols = [c for c in panel.columns if c.startswith("cf_case_")]
    else:
        chart_cols = [c for c in panel.columns if c.startswith("chart_emb_") or c.startswith("chart_c") and "_chart_emb_" in c]
    if bool(recipe_cfg.get("quality_gate", {}).get("enabled", False)) and context_cols:
        threshold = float(recipe_cfg.get("quality_gate", {}).get("threshold", 0.35))
        fallback_mode = str(recipe_cfg.get("quality_gate", {}).get("fallback_recipe", "event_memory_compact"))
        fallback_cols = _infer_context_columns(panel, fallback_mode)
        gated_mask = pd.to_numeric(panel["sample_quality_score"], errors="coerce").fillna(0.0) >= threshold
        for col in context_cols:
            if col in fallback_cols:
                continue
            panel.loc[~gated_mask, col] = 0.0
        panel["quality_gate_threshold"] = threshold
    panel["data_recipe_name"] = str(recipe_cfg.get("name", "base"))
    panel["model_context_enabled"] = bool(context_cols)
    if "chart_available" not in panel.columns:
        panel["chart_available"] = panel[chart_cols].notna().all(axis=1) if chart_cols else False
    if "chart_embedding_source" not in panel.columns:
        panel["chart_embedding_source"] = rr_cfg.get("chart_encoder", {}).get("encoder_name", "none") if chart_cols else "none"
    log.info(
        "panel_built universe=%s horizon=%s rows=%s price_features=%s context_cols=%s chart_cols=%s chart_enabled=%s data_recipe=%s",
        universe,
        horizon,
        len(panel),
        len(feature_cols),
        len(context_cols),
        len(chart_cols),
        bool(chart_cols),
        panel["data_recipe_name"].iloc[0] if len(panel) else "base",
    )
    return panel.replace([np.inf, -np.inf], np.nan), feature_cols, context_cols, chart_cols


def _fit_feature_stats(train: pd.DataFrame, feature_cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not feature_cols:
        empty = np.empty((0,), dtype=np.float32)
        return empty, empty, empty
    arr = train[feature_cols].to_numpy(dtype=np.float32)
    median = np.nanmedian(arr, axis=0).astype(np.float32)
    arr = np.where(np.isfinite(arr), arr, median)
    mean = arr.mean(axis=0).astype(np.float32)
    std = arr.std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return median, mean, std


def _normalise_matrix(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if values.size == 0:
        return values.astype(np.float32), np.zeros((0,), dtype=np.float32)
    mask = np.isfinite(values)
    fill = np.nanmedian(np.where(mask, values, np.nan), axis=0)
    fill = np.where(np.isfinite(fill), fill, 0.0)
    values = np.where(mask, values, fill)
    return values.astype(np.float32), fill.astype(np.float32)


def _curriculum_weight(score: float, mode: str) -> float:
    if mode == "curriculum_reweighted":
        return 0.5 + float(score)
    return 1.0


def make_residual_rank_sequences(
    df: pd.DataFrame,
    feature_cols: list[str],
    median: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    seq_len: int,
    *,
    context_cols: list[str] | None = None,
    chart_cols: list[str] | None = None,
    curriculum: str = "plain",
    require_history: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    batch = make_residual_rank_sequence_batch(
        df,
        feature_cols,
        median,
        mean,
        std,
        seq_len,
        context_cols=context_cols or [],
        chart_cols=chart_cols or [],
        curriculum=curriculum,
        require_history=require_history,
    )
    return batch.price, batch.target, batch.meta


def make_residual_rank_sequence_batch(
    df: pd.DataFrame,
    feature_cols: list[str],
    median: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    seq_len: int,
    *,
    context_cols: list[str],
    chart_cols: list[str],
    curriculum: str,
    require_history: bool = True,
) -> SequenceBatch:
    xs: list[np.ndarray] = []
    ys: list[float] = []
    y_multi_rows: list[np.ndarray] = []
    meta_rows: list[dict[str, Any]] = []
    context_rows: list[np.ndarray] = []
    chart_rows: list[np.ndarray] = []
    weights: list[float] = []
    sorted_df = df.sort_values(["instrument", "datetime"]).copy()
    context_fill = np.zeros(len(context_cols), dtype=np.float32)
    chart_fill = np.zeros(len(chart_cols), dtype=np.float32)
    multi_target_cols = [c for c in sorted(df.columns) if c.startswith("residual_rank_target_h")]
    for _, g in sorted_df.groupby("instrument", sort=False):
        residual_target = g["residual_rank_target"].to_numpy(dtype=np.float32)
        multi_target_vals = g[multi_target_cols].to_numpy(dtype=np.float32) if multi_target_cols else np.zeros((len(g), 0), dtype=np.float32)
        context_vals = g[context_cols].to_numpy(dtype=np.float32) if context_cols else np.zeros((len(g), 0), dtype=np.float32)
        chart_vals = g[chart_cols].to_numpy(dtype=np.float32) if chart_cols else np.zeros((len(g), 0), dtype=np.float32)
        if context_cols:
            context_vals = np.where(np.isfinite(context_vals), context_vals, context_fill)
        if chart_cols:
            chart_vals = np.where(np.isfinite(chart_vals), chart_vals, chart_fill)
        if require_history:
            if len(g) < seq_len:
                continue
            vals = g[feature_cols].to_numpy(dtype=np.float32)
            vals = np.where(np.isfinite(vals), vals, median)
            vals = (vals - mean) / std
            windows = np.lib.stride_tricks.sliding_window_view(vals, seq_len, axis=0)
            if windows.ndim == 4:
                windows = windows.transpose(0, 2, 1, 3).reshape(windows.shape[0], windows.shape[2], windows.shape[3])
            elif windows.ndim == 3 and windows.shape[1] != seq_len:
                windows = np.swapaxes(windows, 1, 2)
            target_idx = np.arange(seq_len - 1, len(g), dtype=np.int64)
            valid_mask = np.isfinite(residual_target[target_idx])
            if not valid_mask.any():
                continue
            take_idx = target_idx[valid_mask]
            xs.append(windows[valid_mask].astype(np.float32, copy=False))
        else:
            take_idx = np.flatnonzero(np.isfinite(residual_target)).astype(np.int64)
            if take_idx.size == 0:
                continue
            xs.append(np.empty((take_idx.size, 0, len(feature_cols)), dtype=np.float32))
        rows = g.iloc[take_idx].copy()
        ys.extend(residual_target[take_idx].astype(float).tolist())
        y_multi_rows.append(multi_target_vals[take_idx].astype(np.float32, copy=False) if multi_target_cols else np.zeros((take_idx.size, 0), dtype=np.float32))
        context_rows.append(context_vals[take_idx].astype(np.float32, copy=False) if context_cols else np.zeros((take_idx.size, 0), dtype=np.float32))
        chart_rows.append(chart_vals[take_idx].astype(np.float32, copy=False) if chart_cols else np.zeros((take_idx.size, 0), dtype=np.float32))
        sample_quality = rows["sample_quality_score"] if "sample_quality_score" in rows.columns else pd.Series(0.0, index=rows.index, dtype=float)
        sample_quality = pd.to_numeric(sample_quality, errors="coerce").fillna(0.0)
        weights.extend([_curriculum_weight(float(x), curriculum) for x in sample_quality])
        meta_rows.extend(
            {
                "datetime": pd.Timestamp(row["datetime"]),
                "instrument": str(row["instrument"]),
                "target": float(row["target"]),
                "target_rank": float(row["target_rank"]),
                "qlib_rank_score": float(row["qlib_rank_score"]),
                "residual_rank_target": float(row["residual_rank_target"]),
                "quality_tier": str(row.get("quality_tier", "low")),
                "sample_quality_score": float(row.get("sample_quality_score", 0.0)),
                "chart_available": bool(row.get("chart_available", False)),
                "chart_embedding_source": str(row.get("chart_embedding_source", "none")),
                "model_context_enabled": bool(len(context_cols) > 0),
                "data_recipe_name": str(row.get("data_recipe_name", "base")),
                "event_type": str(row.get("event_type", "unknown")),
                "impact_direction": str(row.get("impact_direction", "unknown")),
                "scope_event": bool(row.get("scope_event", False)),
                "scope_reliable_event": bool(row.get("scope_reliable_event", False)),
                "scope_earnings": bool(row.get("scope_earnings", False)),
                "scope_mid_4_10d": bool(row.get("scope_mid_4_10d", False)),
            }
            for _, row in rows.iterrows()
        )
    if not xs:
        empty_meta = pd.DataFrame(
            columns=[
                "datetime",
                "instrument",
                "target",
                "target_rank",
                "qlib_rank_score",
                "residual_rank_target",
                "quality_tier",
                "sample_quality_score",
                "chart_available",
                "chart_embedding_source",
                "model_context_enabled",
                "data_recipe_name",
                "event_type",
                "impact_direction",
                "scope_event",
                "scope_reliable_event",
                "scope_earnings",
                "scope_mid_4_10d",
            ]
        )
        return SequenceBatch(
            price=np.empty((0, seq_len if require_history else 0, len(feature_cols)), dtype=np.float32),
            target=np.empty((0,), dtype=np.float32),
            target_multi=np.empty((0, len(multi_target_cols)), dtype=np.float32),
            meta=empty_meta,
            context=np.empty((0, len(context_cols)), dtype=np.float32),
            chart=np.empty((0, len(chart_cols)), dtype=np.float32),
            sample_weight=np.empty((0,), dtype=np.float32),
            base_score=np.empty((0,), dtype=np.float32),
        )
    meta = pd.DataFrame(meta_rows)
    meta["date_code"] = pd.factorize(meta["datetime"], sort=True)[0].astype(np.int64)
    return SequenceBatch(
        price=np.concatenate(xs, axis=0).astype(np.float32, copy=False),
        target=np.asarray(ys, dtype=np.float32),
        target_multi=np.concatenate(y_multi_rows, axis=0).astype(np.float32, copy=False) if y_multi_rows else np.empty((len(meta), 0), dtype=np.float32),
        meta=meta,
        context=np.concatenate(context_rows, axis=0).astype(np.float32, copy=False) if context_rows else np.empty((len(meta), 0), dtype=np.float32),
        chart=np.concatenate(chart_rows, axis=0).astype(np.float32, copy=False) if chart_rows else np.empty((len(meta), 0), dtype=np.float32),
        sample_weight=np.asarray(weights, dtype=np.float32),
        base_score=meta["qlib_rank_score"].to_numpy(dtype=np.float32, copy=True),
    )


def _requires_price_history(backbone: str) -> bool:
    return backbone.startswith("tcn") or backbone.startswith("patchtst") or backbone.startswith("dynamic_patchtst")


def _select_curriculum_rows(meta: pd.DataFrame, curriculum: str, epoch: int, epochs: int) -> tuple[pd.DataFrame, list[str]]:
    if curriculum != "curriculum" or meta.empty:
        tiers = sorted(set(meta["quality_tier"].astype(str).tolist())) if not meta.empty else []
        return meta, tiers
    if epoch <= max(1, epochs // 3):
        requested = ["high"]
    elif epoch <= max(2, 2 * epochs // 3):
        requested = ["high", "mid"]
    else:
        requested = ["high", "mid", "low"]
    selected = meta[meta["quality_tier"].isin(requested)].copy()
    if not selected.empty:
        return selected, requested
    available = [tier for tier in ["high", "mid", "low"] if meta["quality_tier"].eq(tier).any()]
    if not available:
        return meta.iloc[0:0].copy(), requested
    fallback = [available[0]]
    return meta[meta["quality_tier"].isin(fallback)].copy(), fallback


def sampled_pairwise_logistic_rank_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    date_code: torch.Tensor,
    pair_sample_size: int,
    sample_weight: torch.Tensor | None = None,
    base_score: torch.Tensor | None = None,
    max_base_rank_gap: int | None = None,
) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for dt in torch.unique(date_code):
        idx = torch.nonzero(date_code == dt, as_tuple=False).squeeze(-1)
        if idx.numel() < 2:
            continue
        y = target.index_select(0, idx)
        p = pred.index_select(0, idx)
        diff = y[:, None] - y[None, :]
        tri = torch.triu(torch.ones_like(diff, dtype=torch.bool), diagonal=1)
        pair_mask = tri & (diff.abs() > 1e-12)
        if base_score is not None and max_base_rank_gap is not None and max_base_rank_gap > 0:
            base = base_score.index_select(0, idx)
            order = torch.argsort(base, descending=True)
            pos = torch.empty_like(order)
            pos[order] = torch.arange(order.numel(), device=order.device)
            pos_gap = (pos[:, None] - pos[None, :]).abs()
            pair_mask = pair_mask & (pos_gap <= int(max_base_rank_gap))
        pair_idx = torch.nonzero(pair_mask, as_tuple=False)
        if pair_idx.numel() == 0:
            continue
        if pair_sample_size > 0 and pair_idx.shape[0] > pair_sample_size:
            choose = torch.randperm(pair_idx.shape[0], device=pair_idx.device)[:pair_sample_size]
            pair_idx = pair_idx.index_select(0, choose)
        left = pair_idx[:, 0]
        right = pair_idx[:, 1]
        sign = torch.sign(diff[left, right])
        margin = p.index_select(0, left) - p.index_select(0, right)
        pair_loss = torch.nn.functional.softplus(-sign * margin)
        if sample_weight is not None:
            w_left = sample_weight.index_select(0, idx).index_select(0, left)
            w_right = sample_weight.index_select(0, idx).index_select(0, right)
            pair_loss = pair_loss * 0.5 * (w_left + w_right)
        losses.append(pair_loss.mean())
    if not losses:
        return pred.sum() * 0.0
    return torch.stack(losses).mean()


def local_pairwise_gain_target(
    delta: torch.Tensor,
    target: torch.Tensor,
    date_code: torch.Tensor,
    *,
    base_score: torch.Tensor,
    max_base_rank_gap: int,
) -> torch.Tensor:
    work_dtype = torch.float32
    gain = torch.zeros_like(delta, dtype=work_dtype)
    for dt in torch.unique(date_code):
        idx = torch.nonzero(date_code == dt, as_tuple=False).squeeze(-1)
        if idx.numel() < 3:
            continue
        y = target.index_select(0, idx).to(work_dtype)
        d = delta.index_select(0, idx).to(work_dtype)
        base = base_score.index_select(0, idx).to(work_dtype)
        order = torch.argsort(base, descending=True)
        pos = torch.empty_like(order)
        pos[order] = torch.arange(order.numel(), device=order.device)
        diff = y[:, None] - y[None, :]
        tri = torch.triu(torch.ones_like(diff, dtype=torch.bool), diagonal=1)
        pos_gap = (pos[:, None] - pos[None, :]).abs()
        pair_mask = tri & (diff.abs() > 1e-12) & (pos_gap <= int(max_base_rank_gap))
        pair_idx = torch.nonzero(pair_mask, as_tuple=False)
        if pair_idx.numel() == 0:
            continue
        left = pair_idx[:, 0]
        right = pair_idx[:, 1]
        sign = torch.sign(diff[left, right])
        margin = d.index_select(0, left) - d.index_select(0, right)
        helpful = (sign * margin) > 0.0
        helpful_f = helpful.to(work_dtype)
        contrib = torch.zeros_like(d, dtype=work_dtype)
        contrib.index_add_(0, left, helpful_f)
        contrib.index_add_(0, right, helpful_f)
        counts = torch.zeros_like(d, dtype=work_dtype)
        ones = torch.ones_like(helpful_f, dtype=work_dtype)
        counts.index_add_(0, left, ones)
        counts.index_add_(0, right, ones)
        ratio = contrib / counts.clamp_min(1.0)
        gain.index_copy_(0, idx, ratio)
    return gain.to(delta.dtype)


def counterfactual_margin_consistency_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    cf_margin: torch.Tensor,
    cf_confidence: torch.Tensor,
    event_mask: torch.Tensor,
) -> torch.Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    mask = event_mask & torch.isfinite(cf_margin) & torch.isfinite(cf_confidence)
    if not mask.any():
        return pred.sum() * 0.0
    pred_m = pred[mask]
    target_m = target[mask]
    margin_m = cf_margin[mask]
    conf_m = cf_confidence[mask].clamp(0.0, 1.0)
    residual_sign = torch.sign(target_m)
    margin_sign = torch.sign(margin_m)
    valid = residual_sign.abs() > 0
    if not valid.any():
        return pred.sum() * 0.0
    pred_m = pred_m[valid]
    residual_sign = residual_sign[valid]
    margin_sign = margin_sign[valid]
    conf_m = conf_m[valid]
    direction_target = residual_sign * margin_sign
    return (torch.nn.functional.softplus(-direction_target * pred_m) * conf_m).mean()


def counterfactual_incremental_alignment_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    base_score: torch.Tensor,
    cf_incremental: torch.Tensor,
    cf_confidence: torch.Tensor,
    event_mask: torch.Tensor,
) -> torch.Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    mask = event_mask & torch.isfinite(cf_incremental) & torch.isfinite(cf_confidence)
    if not mask.any():
        return pred.sum() * 0.0
    delta_pred = pred[mask] - base_score[mask]
    delta_target = target[mask]
    cf_inc = cf_incremental[mask]
    cf_conf = cf_confidence[mask].clamp(0.0, 1.0)
    signed_target = torch.sign(delta_target) * torch.abs(cf_inc)
    return (torch.nn.functional.smooth_l1_loss(delta_pred, signed_target, reduction="none") * cf_conf).mean()


def _predicted_horizon_weights(
    aux: dict[str, torch.Tensor],
    horizons: list[int],
    device: str,
    *,
    sigma: float,
) -> torch.Tensor | None:
    if not horizons:
        return None
    pred_key = None
    if "predicted_horizon" in aux:
        pred_key = "predicted_horizon"
    elif "chart_predicted_horizon" in aux:
        pred_key = "chart_predicted_horizon"
    if pred_key is None:
        return None
    pred_h = aux[pred_key].reshape(-1, 1).to(device)
    h_tensor = torch.tensor(horizons, dtype=pred_h.dtype, device=device).reshape(1, -1)
    sigma = max(1e-6, float(sigma))
    weights = torch.exp(-0.5 * ((pred_h - h_tensor) / sigma) ** 2)
    denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
    return weights / denom


def _build_date_batches(meta: pd.DataFrame, max_dates_per_batch: int, max_names_per_date: int, rng: np.random.Generator) -> list[np.ndarray]:
    date_to_idx = meta.groupby("date_code").indices
    dates = list(date_to_idx.keys())
    rng.shuffle(dates)
    batches: list[np.ndarray] = []
    for start in range(0, len(dates), max(1, max_dates_per_batch)):
        picked = dates[start : start + max(1, max_dates_per_batch)]
        batch_parts: list[np.ndarray] = []
        for dt in picked:
            idx = np.asarray(date_to_idx[dt], dtype=np.int64)
            if max_names_per_date > 0 and len(idx) > max_names_per_date:
                idx = rng.choice(idx, size=max_names_per_date, replace=False)
            batch_parts.append(np.sort(idx))
        if batch_parts:
            batches.append(np.concatenate(batch_parts))
    return batches


def _build_train_loader(
    batch: SequenceBatch,
    batch_indices: list[np.ndarray],
    *,
    num_workers: int,
    pin_memory: bool,
    persistent_workers: bool,
    prefetch_factor: int,
) -> DataLoader:
    dataset = TensorDataset(
        torch.from_numpy(batch.price),
        torch.from_numpy(batch.target),
        torch.from_numpy(batch.target_multi),
        torch.from_numpy(batch.meta["date_code"].to_numpy(dtype=np.int64)),
        torch.from_numpy(batch.context),
        torch.from_numpy(batch.chart),
        torch.from_numpy(batch.sample_weight),
        torch.from_numpy(batch.base_score),
        torch.from_numpy(batch.meta.get("scope_event", pd.Series(False, index=batch.meta.index)).to_numpy(dtype=np.float32)),
    )
    sampler = IndexBatchSampler(batch_indices)
    loader_kwargs: dict[str, Any] = {
        "batch_sampler": sampler,
        "num_workers": max(0, int(num_workers)),
        "pin_memory": bool(pin_memory),
    }
    if int(num_workers) > 0:
        loader_kwargs["persistent_workers"] = bool(persistent_workers)
        loader_kwargs["prefetch_factor"] = max(2, int(prefetch_factor))
    return DataLoader(dataset, **loader_kwargs)


def _rankic_from_arrays(meta: pd.DataFrame, pred: np.ndarray, y: np.ndarray) -> float:
    if len(meta) == 0:
        return float("nan")
    tmp = meta.copy()
    tmp["pred"] = pred
    tmp["y"] = y
    vals = []
    for _, g in tmp.groupby("datetime"):
        if len(g) < 3 or g["pred"].nunique() < 2:
            continue
        corr = g["y"].corr(g["pred"], method="spearman")
        if pd.notna(corr):
            vals.append(float(corr))
    return float(np.mean(vals)) if vals else float("nan")


def _predict_deep(
    model: nn.Module,
    price_x: np.ndarray,
    context_x: np.ndarray,
    chart_x: np.ndarray,
    base_score_x: np.ndarray,
    device: str,
    batch_size: int,
    mixed_precision: bool,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    model.eval()
    preds: list[np.ndarray] = []
    aux_parts: dict[str, list[np.ndarray]] = {}
    dataset = TensorDataset(
        torch.from_numpy(price_x),
        torch.from_numpy(context_x),
        torch.from_numpy(chart_x),
        torch.from_numpy(base_score_x),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=device == "cuda")
    with torch.no_grad():
        for price_b, context_b, chart_b, base_score_b in loader:
            price_b = price_b.to(device, non_blocking=True)
            context_b = context_b.to(device, non_blocking=True)
            chart_b = chart_b.to(device, non_blocking=True)
            base_score_b = base_score_b.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed_precision and device == "cuda"):
                if hasattr(model, "forward_with_aux"):
                    pred, aux = model.forward_with_aux(
                        price_b if price_b.shape[-1] > 0 else None,
                        context_b if context_b.shape[-1] > 0 else None,
                        chart_b if chart_b.shape[-1] > 0 else None,
                        base_score_b,
                    )
                else:
                    pred = model(
                        price_b if price_b.shape[-1] > 0 else None,
                        context_b if context_b.shape[-1] > 0 else None,
                        chart_b if chart_b.shape[-1] > 0 else None,
                        base_score_b,
                    )
                    aux = {}
            preds.append(pred.detach().float().cpu().numpy())
            for key, value in aux.items():
                aux_parts.setdefault(key, []).append(value.detach().float().cpu().numpy())
    merged_aux = {key: np.concatenate(vals) for key, vals in aux_parts.items()} if aux_parts else {}
    return (np.concatenate(preds) if preds else np.empty((0,), dtype=np.float32), merged_aux)


def _flatten_aux_array(key: str, value: np.ndarray) -> dict[str, np.ndarray]:
    arr = np.asarray(value)
    if arr.ndim <= 1:
        return {key: arr.reshape(-1)}
    if arr.ndim == 2:
        return {f"{key}_{i}": arr[:, i] for i in range(arr.shape[1])}
    flat = arr.reshape(arr.shape[0], -1)
    return {f"{key}_{i}": flat[:, i] for i in range(flat.shape[1])}


def _inference_batch_size(rr_cfg: dict[str, Any], train_batch_size: int) -> int:
    batch = max(1, int(rr_cfg.get("inference_batch_size", train_batch_size * 2)))
    backbone = str(rr_cfg.get("backbone", "tcn"))
    if backbone.startswith("patchtst") or backbone.startswith("dynamic_patchtst"):
        batch = min(batch, int(rr_cfg.get("patchtst_inference_batch_size", 256)))
    elif backbone in {"chart_encoder", "vlm_chart_event_memory"}:
        batch = min(batch, int(rr_cfg.get("chart_inference_batch_size", 4096)))
    return max(1, batch)


def _build_model(rr_cfg: dict[str, Any], n_price_features: int, n_context: int, n_chart: int) -> ResidualRankDeepModel:
    backbone_name = str(rr_cfg.get("backbone", "tcn"))
    hidden_dim = int(rr_cfg.get("hidden_dim", 128))
    dropout = float(rr_cfg.get("dropout", 0.2))
    seq_len = int(rr_cfg.get("seq_len", 30))
    price_backbone: nn.Module | None
    if backbone_name.startswith("tcn"):
        price_backbone = TCNBackbone(
            n_price_features,
            hidden_dim,
            int(rr_cfg.get("num_blocks", 4)),
            int(rr_cfg.get("kernel_size", 3)),
            dropout,
        )
    elif backbone_name.startswith("patchtst"):
        price_backbone = ResidualRankPatchTSTBackbone(
            input_dim=n_price_features,
            seq_len=seq_len,
            patch_len=int(rr_cfg.get("patch_len", 6)),
            stride=int(rr_cfg.get("stride", 3)),
            d_model=int(rr_cfg.get("d_model", hidden_dim)),
            n_heads=int(rr_cfg.get("n_heads", 4)),
            n_layers=int(rr_cfg.get("n_layers", 2)),
            d_ff=int(rr_cfg.get("d_ff", hidden_dim * 2)),
            dropout=dropout,
        )
    elif backbone_name.startswith("dynamic_patchtst"):
        price_backbone = DynamicPatchTSTBackbone(
            input_dim=n_price_features,
            seq_len=seq_len,
            patch_len=int(rr_cfg.get("patch_len", 6)),
            stride=int(rr_cfg.get("stride", 3)),
            d_model=int(rr_cfg.get("d_model", hidden_dim)),
            n_heads=int(rr_cfg.get("n_heads", 4)),
            n_layers=int(rr_cfg.get("n_layers", 2)),
            d_ff=int(rr_cfg.get("d_ff", hidden_dim * 2)),
            dropout=dropout,
            context_dim=n_context,
            min_effective_len=float(rr_cfg.get("dynamic_min_seq_len", max(4, seq_len // 6))),
            gate_temperature=float(rr_cfg.get("dynamic_seq_gate_temperature", 2.0)),
            horizon_min=float(rr_cfg.get("dynamic_horizon_min", 1.0)),
            horizon_max=float(rr_cfg.get("dynamic_horizon_max", 10.0)),
        )
    elif backbone_name in {"chart_encoder", "vlm_chart_event_memory", "dynamic_chart_encoder", "multiscale_chart_encoder_3s", "counterfactual_case_encoder"}:
        price_backbone = None
    else:
        raise ValueError(f"unsupported backbone: {backbone_name}")
    return ResidualRankDeepModel(
        backbone_name=backbone_name,
        price_backbone=price_backbone,
        context_dim=n_context,
        chart_dim=n_chart,
        hidden_dim=hidden_dim,
        dropout=dropout,
        multiscale_router_temperature=float(rr_cfg.get("multiscale_router_temperature", 0.7)),
        multiscale_score_blend_weight=float(rr_cfg.get("multiscale_score_blend_weight", 1.0)),
        multiscale_expert_train_blend_weight=float(rr_cfg.get("multiscale_expert_train_blend_weight", 0.0)),
        preference_train_blend_weight=float(rr_cfg.get("preference_train_blend_weight", 0.0)),
        preference_switch_train_blend_weight=float(rr_cfg.get("preference_switch_train_blend_weight", 0.0)),
        preference_gate_mode=str(rr_cfg.get("preference_gate_mode", "free")),
        defer_gate_mode=str(rr_cfg.get("defer_gate_mode", "free")),
        defer_train_blend_weight=float(rr_cfg.get("defer_train_blend_weight", 0.0)),
        basecorrector_enabled=bool(rr_cfg.get("basecorrector_enabled", False)),
        basecorrector_max_delta=float(rr_cfg.get("basecorrector_max_delta", 0.20)),
        basecorrector_alpha_cap=float(rr_cfg.get("basecorrector_alpha_cap", 0.20)),
        retrieval_gate_enabled=bool(rr_cfg.get("retrieval_gate_enabled", False)),
        retrieval_gate_max_delta=float(rr_cfg.get("retrieval_gate_max_delta", 0.20)),
        local_reranker_enabled=bool(rr_cfg.get("local_reranker_enabled", False)),
        local_reranker_max_delta=float(rr_cfg.get("local_reranker_max_delta", 0.10)),
        local_reranker_selector_enabled=bool(rr_cfg.get("local_reranker_selector_enabled", False)),
    )


def fit_residual_rank_deep(
    train: pd.DataFrame,
    val: pd.DataFrame,
    feature_cols: list[str],
    cfg: dict[str, Any],
    *,
    context_cols: list[str],
    chart_cols: list[str],
) -> ResidualRankFit:
    _require_torch()
    rr_cfg = _deep_cfg(cfg)
    seq_len = int(rr_cfg.get("seq_len", 30))
    epochs = int(rr_cfg.get("max_epochs", 30))
    patience = int(rr_cfg.get("patience", 5))
    lr = float(rr_cfg.get("learning_rate", 1e-3))
    weight_decay = float(rr_cfg.get("weight_decay", 1e-4))
    grad_clip = float(rr_cfg.get("gradient_clip", 1.0))
    batch_size = int(rr_cfg.get("batch_size", 2048))
    max_dates_per_batch = int(rr_cfg.get("max_dates_per_batch", 2))
    max_names_per_date = int(rr_cfg.get("max_names_per_date", 512))
    pair_sample_size = int(rr_cfg.get("pair_sample_size", 4096))
    basecorrector_local_pair_gap = int(rr_cfg.get("basecorrector_local_pair_gap", 0))
    local_reranker_pair_gap = int(rr_cfg.get("local_reranker_pair_gap", 0))
    huber_weight = float(rr_cfg.get("huber_weight", 0.2))
    basecorrector_aux_weight = float(rr_cfg.get("basecorrector_aux_weight", 0.05))
    basecorrector_alpha_weight = float(rr_cfg.get("basecorrector_alpha_weight", 0.02))
    basecorrector_delta_weight = float(rr_cfg.get("basecorrector_delta_weight", 0.01))
    basecorrector_base_deviation_weight = float(rr_cfg.get("basecorrector_base_deviation_weight", 0.10))
    retrieval_gate_aux_weight = float(rr_cfg.get("retrieval_gate_aux_weight", 0.05))
    retrieval_gate_entropy_weight = float(rr_cfg.get("retrieval_gate_entropy_weight", 0.01))
    retrieval_gate_abstain_target = float(rr_cfg.get("retrieval_gate_abstain_target", 0.20))
    retrieval_gate_delta_l2_weight = float(rr_cfg.get("retrieval_gate_delta_l2_weight", 0.02))
    local_reranker_aux_weight = float(rr_cfg.get("local_reranker_aux_weight", 0.05))
    local_reranker_delta_weight = float(rr_cfg.get("local_reranker_delta_weight", 0.01))
    local_reranker_selector_weight = float(rr_cfg.get("local_reranker_selector_weight", 0.05))
    local_reranker_selector_target = float(rr_cfg.get("local_reranker_selector_target", 0.15))
    local_reranker_selector_bandwidth = int(rr_cfg.get("local_reranker_selector_bandwidth", 48))
    chart_expert_rank_loss_weight = float(rr_cfg.get("chart_expert_rank_loss_weight", 0.0))
    preference_gate_reg_weight = float(rr_cfg.get("preference_gate_reg_weight", 0.0))
    preference_gate_target = float(rr_cfg.get("preference_gate_target", 0.10))
    preference_gate_event_relief = float(rr_cfg.get("preference_gate_event_relief", 0.50))
    defer_gate_reg_weight = float(rr_cfg.get("defer_gate_reg_weight", 0.0))
    defer_gate_target_scale = float(rr_cfg.get("defer_gate_target_scale", 1.0))
    defer_gate_target_bias = float(rr_cfg.get("defer_gate_target_bias", 0.0))
    auxiliary_loss_weight = float(rr_cfg.get("auxiliary_horizon_loss_weight", 0.2))
    auxiliary_horizons = [int(h) for h in rr_cfg.get("auxiliary_horizons", [])]
    auxiliary_horizon_sigma = float(rr_cfg.get("auxiliary_horizon_sigma", 2.0))
    router_entropy_weight = float(rr_cfg.get("chart_router_entropy_weight", 0.0))
    counterfactual_margin_loss_weight = float(rr_cfg.get("counterfactual_margin_loss_weight", 0.0))
    counterfactual_incremental_loss_weight = float(rr_cfg.get("counterfactual_incremental_loss_weight", 0.0))
    mixed_precision = bool(rr_cfg.get("mixed_precision", True))
    train_loader_workers = int(rr_cfg.get("train_loader_workers", 4))
    train_loader_prefetch = int(rr_cfg.get("train_loader_prefetch_factor", 4))
    train_loader_persistent = bool(rr_cfg.get("train_loader_persistent_workers", True))
    curriculum = str(rr_cfg.get("curriculum", "plain"))
    device = require_cuda_device(rr_cfg)
    _configure_cuda_runtime(rr_cfg)
    require_history = _requires_price_history(str(rr_cfg.get("backbone", "tcn")))
    local_reranker_enabled = bool(rr_cfg.get("local_reranker_enabled", False))
    local_reranker_selector_enabled = bool(rr_cfg.get("local_reranker_selector_enabled", False))
    basecorrector_enabled = bool(rr_cfg.get("basecorrector_enabled", False))
    retrieval_gate_enabled = bool(rr_cfg.get("retrieval_gate_enabled", False))
    inference_batch_size = _inference_batch_size(rr_cfg, batch_size)

    median, mean, std = _fit_feature_stats(train, feature_cols)
    train_batch = make_residual_rank_sequence_batch(
        train,
        feature_cols,
        median,
        mean,
        std,
        seq_len,
        context_cols=context_cols,
        chart_cols=chart_cols,
        curriculum=curriculum,
        require_history=require_history,
    )
    val_batch = make_residual_rank_sequence_batch(
        val,
        feature_cols,
        median,
        mean,
        std,
        seq_len,
        context_cols=context_cols,
        chart_cols=chart_cols,
        curriculum=curriculum,
        require_history=require_history,
    )
    if len(train_batch.price) == 0:
        raise ValueError("no residual rank training sequences were built")
    log.info(
        "fit_start backbone=%s train_seq=%s val_seq=%s seq_len=%s price_features=%s context=%s chart=%s curriculum=%s device=%s",
        rr_cfg.get("backbone", "tcn"),
        len(train_batch.price),
        len(val_batch.price),
        seq_len,
        len(feature_cols),
        len(context_cols),
        len(chart_cols),
        curriculum,
        device,
    )

    model = _build_model(rr_cfg, len(feature_cols), len(context_cols), len(chart_cols)).to(device)
    context_index = {name: idx for idx, name in enumerate(context_cols)}
    enable_compile = bool(rr_cfg.get("compile", False))
    if enable_compile and hasattr(torch, "compile"):
        model = torch.compile(model)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    huber = nn.SmoothL1Loss(reduction="none")
    scaler = torch.cuda.amp.GradScaler(enabled=mixed_precision and device == "cuda")
    pin = bool(rr_cfg.get("pin_memory_tensors", True)) and device == "cuda"
    val_base_score = val_batch.base_score
    rng = np.random.default_rng(int(cfg.get("seed", 0)))

    best_state: dict[str, torch.Tensor] | None = None
    best_val = -float("inf")
    best_epoch = 0
    stale = 0
    eff_batch_size = max(1, min(batch_size, len(train_batch.price)))
    truncate_large_batches = bool(rr_cfg.get("truncate_large_batches", False))
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_n = 0
        meta_epoch, active_tiers = _select_curriculum_rows(train_batch.meta, curriculum, epoch, epochs)
        batches = _build_date_batches(meta_epoch, max_dates_per_batch=max_dates_per_batch, max_names_per_date=max_names_per_date, rng=rng)
        log.info(
            "epoch_start backbone=%s epoch=%s batches=%s eligible_rows=%s tiers=%s",
            rr_cfg.get("backbone", "tcn"),
            epoch,
            len(batches),
            len(meta_epoch),
            ",".join(active_tiers) if active_tiers else "none",
        )
        if truncate_large_batches:
            batches = [idx_np[:eff_batch_size] if len(idx_np) > eff_batch_size else idx_np for idx_np in batches]
        train_loader = _build_train_loader(
            train_batch,
            batches,
            num_workers=train_loader_workers,
            pin_memory=pin,
            persistent_workers=train_loader_persistent,
            prefetch_factor=train_loader_prefetch,
        )
        for price_b, target_b, target_multi_b, date_b, context_b, chart_b, weight_b, base_score_b, scope_event_b in train_loader:
            price_b = price_b.to(device, non_blocking=True)
            target_b = target_b.to(device, non_blocking=True)
            target_multi_b = target_multi_b.to(device, non_blocking=True)
            date_b = date_b.to(device, non_blocking=True)
            context_b = context_b.to(device, non_blocking=True)
            chart_b = chart_b.to(device, non_blocking=True)
            weight_b = weight_b.to(device, non_blocking=True)
            base_score_b = base_score_b.to(device, non_blocking=True)
            scope_event_b = scope_event_b.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=mixed_precision and device == "cuda"):
                pred, aux = model.forward_with_aux(
                    price_b if price_b.shape[-1] > 0 else None,
                    context_b if context_b.shape[-1] > 0 else None,
                    chart_b if chart_b.shape[-1] > 0 else None,
                    base_score_b,
                )
                pair_loss = sampled_pairwise_logistic_rank_loss(
                    pred,
                    target_b,
                    date_b,
                    pair_sample_size,
                    sample_weight=weight_b,
                    base_score=base_score_b if (basecorrector_enabled or local_reranker_enabled or retrieval_gate_enabled) else None,
                    max_base_rank_gap=(
                        basecorrector_local_pair_gap if basecorrector_enabled else local_reranker_pair_gap if (local_reranker_enabled or retrieval_gate_enabled) else None
                    ),
                )
                point_loss = huber(pred, target_b)
                if curriculum == "curriculum_reweighted":
                    point_loss = (point_loss * weight_b).mean()
                else:
                    point_loss = point_loss.mean()
                loss = pair_loss + huber_weight * point_loss
                if counterfactual_margin_loss_weight > 0.0 and "cf_support_margin" in context_index and "cf_combined_confidence" in context_index:
                    loss = loss + counterfactual_margin_loss_weight * counterfactual_margin_consistency_loss(
                        pred,
                        target_b,
                        context_b[:, context_index["cf_support_margin"]],
                        context_b[:, context_index["cf_combined_confidence"]],
                        scope_event_b > 0.5,
                    )
                if counterfactual_incremental_loss_weight > 0.0 and "cf_event_incremental" in context_index and "cf_combined_confidence" in context_index:
                    loss = loss + counterfactual_incremental_loss_weight * counterfactual_incremental_alignment_loss(
                        pred,
                        target_b,
                        base_score_b.reshape(-1),
                        context_b[:, context_index["cf_event_incremental"]],
                        context_b[:, context_index["cf_combined_confidence"]],
                        scope_event_b > 0.5,
                    )
                if basecorrector_enabled:
                    aux_target = target_b
                    if "basecorrector_delta" in aux:
                        delta_loss = huber(aux["basecorrector_delta"], aux_target)
                        loss = loss + basecorrector_aux_weight * delta_loss.mean()
                    if "basecorrector_alpha" in aux:
                        loss = loss + basecorrector_alpha_weight * aux["basecorrector_alpha"].mean()
                    if "basecorrector_delta" in aux:
                        loss = loss + basecorrector_delta_weight * aux["basecorrector_delta"].pow(2).mean()
                    loss = loss + basecorrector_base_deviation_weight * (pred - base_score_b).pow(2).mean()
                if retrieval_gate_enabled:
                    aux_target = target_b - base_score_b
                    if "retrieval_delta" in aux:
                        retrieval_loss = huber(aux["retrieval_delta"], aux_target)
                        loss = loss + retrieval_gate_aux_weight * retrieval_loss.mean()
                        loss = loss + retrieval_gate_delta_l2_weight * aux["retrieval_delta"].pow(2).mean()
                    if "retrieval_gate_probs" in aux:
                        gate_probs = aux["retrieval_gate_probs"].clamp(1e-6, 1.0)
                        gate_entropy = -(gate_probs * gate_probs.log()).sum(dim=-1).mean()
                        abstain_budget = (gate_probs[:, 1].mean() - retrieval_gate_abstain_target).pow(2)
                        loss = loss - retrieval_gate_entropy_weight * gate_entropy + retrieval_gate_aux_weight * abstain_budget
                if local_reranker_enabled:
                    aux_target = target_b - base_score_b
                    if "local_reranker_delta" in aux:
                        rerank_loss = huber(aux["local_reranker_delta"], aux_target)
                        loss = loss + local_reranker_aux_weight * rerank_loss.mean()
                        loss = loss + local_reranker_delta_weight * aux["local_reranker_delta"].pow(2).mean()
                    if local_reranker_selector_enabled and "local_reranker_selector_raw" in aux and "local_reranker_selector_prob" in aux:
                        base_order = torch.argsort(base_score_b, descending=True)
                        base_pos = torch.empty_like(base_order)
                        base_pos[base_order] = torch.arange(base_order.numel(), device=base_order.device)
                        dist_from_top = base_pos.float()
                        band_mask = (dist_from_top <= float(local_reranker_selector_bandwidth)).float()
                        pair_gain = local_pairwise_gain_target(
                            aux["local_reranker_delta"].detach(),
                            target_b.detach(),
                            date_b.detach(),
                            base_score=base_score_b.detach(),
                            max_base_rank_gap=max(1, local_reranker_pair_gap),
                        )
                        target_mask = (band_mask * (pair_gain > pair_gain.median()).float()).detach()
                        selector_logits = aux["local_reranker_selector_raw"]
                        selector_prob = aux["local_reranker_selector_prob"].clamp(1e-6, 1.0 - 1e-6)
                        selector_bce = torch.nn.functional.binary_cross_entropy_with_logits(selector_logits, target_mask)
                        selector_budget = (selector_prob.mean() - local_reranker_selector_target).pow(2)
                        loss = loss + local_reranker_selector_weight * (selector_bce + selector_budget)
                if router_entropy_weight != 0.0 and "chart_router_entropy" in aux:
                    loss = loss + router_entropy_weight * aux["chart_router_entropy"].mean()
                if chart_expert_rank_loss_weight > 0.0:
                    expert_keys = sorted(
                        [key for key in aux.keys() if key.startswith("chart_expert_score_") and key[len("chart_expert_score_"):].isdigit()],
                        key=lambda x: int(x.rsplit("_", 1)[-1]),
                    )
                    expert_losses = []
                    for key in expert_keys:
                        expert_pred = aux[key]
                        expert_losses.append(
                            sampled_pairwise_logistic_rank_loss(
                                expert_pred,
                                target_b,
                                date_b,
                                pair_sample_size,
                                sample_weight=weight_b,
                            )
                        )
                    if expert_losses:
                        loss = loss + chart_expert_rank_loss_weight * torch.stack(expert_losses).mean()
                if preference_gate_reg_weight > 0.0 and "preference_gate" in aux:
                    gate_target = torch.full_like(aux["preference_gate"], preference_gate_target)
                    event_strength = torch.zeros_like(aux["preference_gate"])
                    if context_b.shape[-1] > 0:
                        event_strength = context_b.abs().mean(dim=-1).clamp(0.0, 1.0)
                    penalty = (aux["preference_gate"] - gate_target).pow(2)
                    penalty = penalty * (1.0 - preference_gate_event_relief * event_strength).clamp_min(0.1)
                    loss = loss + preference_gate_reg_weight * penalty.mean()
                if defer_gate_reg_weight > 0.0 and "defer_gate" in aux:
                    defer_target = (target_b.abs() * defer_gate_target_scale + defer_gate_target_bias).clamp(0.0, 1.0)
                    loss = loss + defer_gate_reg_weight * torch.nn.functional.mse_loss(aux["defer_gate"], defer_target)
                if auxiliary_horizons and target_multi_b.shape[-1] == len(auxiliary_horizons):
                    horizon_weights = _predicted_horizon_weights(
                        aux,
                        auxiliary_horizons,
                        device,
                        sigma=auxiliary_horizon_sigma,
                    )
                    if horizon_weights is not None:
                        aux_losses = []
                        for j, _ in enumerate(auxiliary_horizons):
                            target_aux = target_multi_b[:, j]
                            valid_mask = torch.isfinite(target_aux)
                            if valid_mask.sum() < 2:
                                continue
                            aux_loss = huber(pred[valid_mask], target_aux[valid_mask])
                            aux_weight = horizon_weights[valid_mask, j]
                            aux_losses.append((aux_loss * aux_weight).mean())
                        if aux_losses:
                            loss = loss + auxiliary_loss_weight * torch.stack(aux_losses).mean()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(opt)
            scaler.update()
            batch_n = int(target_b.shape[0])
            total_loss += float(loss.detach().cpu()) * batch_n
            total_n += batch_n
        val_pred, _ = _predict_deep(
            model,
            val_batch.price,
            val_batch.context,
            val_batch.chart,
            val_base_score,
            device,
            inference_batch_size,
            mixed_precision,
        ) if len(val_batch.price) else np.empty((0,), dtype=np.float32)
        val_rankic = _rankic_from_arrays(val_batch.meta, val_pred, val_batch.target)
        log.info(
            "residual_rank_deep backbone=%s epoch=%s train_loss=%.6f val_residual_rankic=%.6f curriculum=%s context=%s chart=%s",
            rr_cfg.get("backbone", "tcn"),
            epoch,
            total_loss / max(total_n, 1),
            val_rankic,
            curriculum,
            len(context_cols),
            len(chart_cols),
        )
        score = val_rankic if pd.notna(val_rankic) else -float("inf")
        if score > best_val + 1e-6:
            best_val = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return ResidualRankFit(
        model=model,
        feature_cols=feature_cols,
        feature_median=median,
        feature_mean=mean,
        feature_std=std,
        seq_len=seq_len,
        device=device,
        best_epoch=best_epoch,
        best_val_rankic=best_val,
        backbone=str(rr_cfg.get("backbone", "tcn")),
        context_cols=context_cols,
        chart_cols=chart_cols,
    )


def fit_residual_rank_tcn(train: pd.DataFrame, val: pd.DataFrame, feature_cols: list[str], cfg: dict[str, Any]) -> ResidualRankFit:
    return fit_residual_rank_deep(train, val, feature_cols, cfg, context_cols=[], chart_cols=[])


def residual_shrinkage_weight(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    rr_cfg = _deep_cfg(cfg)
    shrink_cfg = rr_cfg.get("residual_shrinkage", {})
    if not bool(shrink_cfg.get("enabled", True)):
        return pd.Series(1.0, index=df.index, dtype=float)
    conf = pd.to_numeric(df.get("memory_confidence", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    abs_t = pd.to_numeric(df.get("residual_tstat", 0.0), errors="coerce").fillna(0.0).abs()
    n_matches = pd.to_numeric(df.get("n_matches", 0.0), errors="coerce").fillna(0.0).clip(lower=0.0)
    conf_floor = float(shrink_cfg.get("confidence_floor", 0.0))
    conf_pow = float(shrink_cfg.get("confidence_power", 1.0))
    t_scale = float(shrink_cfg.get("tstat_scale", 2.5))
    n_scale = float(shrink_cfg.get("n_matches_scale", 3.0))
    min_weight = float(shrink_cfg.get("min_weight", 0.0))
    conf_term = np.power(conf.clip(lower=conf_floor), conf_pow)
    t_term = np.tanh(abs_t / max(t_scale, 1e-6))
    n_term = np.tanh(n_matches / max(n_scale, 1e-6))
    weight = conf_term * t_term * n_term
    return pd.Series(np.clip(weight, min_weight, 1.0), index=df.index, dtype=float)


def apply_residual_rank_deep(df: pd.DataFrame, fit: ResidualRankFit, cfg: dict[str, Any]) -> pd.DataFrame:
    rr_cfg = _deep_cfg(cfg)
    batch_size = int(rr_cfg.get("batch_size", 2048))
    mixed_precision = bool(rr_cfg.get("mixed_precision", True))
    inference_batch_size = _inference_batch_size(rr_cfg, batch_size)
    batch = make_residual_rank_sequence_batch(
        df,
        fit.feature_cols,
        fit.feature_median,
        fit.feature_mean,
        fit.feature_std,
        fit.seq_len,
        context_cols=fit.context_cols,
        chart_cols=fit.chart_cols,
        curriculum=str(rr_cfg.get("curriculum", "plain")),
        require_history=_requires_price_history(fit.backbone),
    )
    out = df.copy()
    out["raw_residual_score"] = np.nan
    if len(batch.price):
        pred, aux = _predict_deep(
            fit.model,
            batch.price,
            batch.context,
            batch.chart,
            batch.base_score,
            fit.device,
            inference_batch_size,
            mixed_precision,
        )
        pred_df = batch.meta[["datetime", "instrument", "quality_tier", "sample_quality_score", "chart_available", "chart_embedding_source", "model_context_enabled"]].copy()
        if "data_recipe_name" in batch.meta.columns:
            pred_df["data_recipe_name"] = batch.meta["data_recipe_name"].values
        pred_df["raw_residual_score"] = pred
        for key, value in aux.items():
            for flat_key, flat_value in _flatten_aux_array(key, value).items():
                pred_df[flat_key] = flat_value
        out = out.drop(columns=["raw_residual_score"], errors="ignore").merge(pred_df, on=["datetime", "instrument"], how="left")
    out["raw_residual_score"] = pd.to_numeric(out["raw_residual_score"], errors="coerce")
    out["residual_score"] = out.groupby("datetime")["raw_residual_score"].transform(daily_rank_score)
    out["residual_score"] = pd.to_numeric(out["residual_score"], errors="coerce").fillna(0.0)
    out["residual_shrinkage_weight"] = residual_shrinkage_weight(out, cfg)
    out["residual_score"] = out["residual_score"] * out["residual_shrinkage_weight"]
    out["multiscale_rank_moe_component"] = _multiscale_rank_moe_component(out)
    out["fused_residual_component"] = _fused_residual_component(out, rr_cfg)
    if bool(rr_cfg.get("local_reranker_enabled", False)):
        out["local_reranker_delta"] = pd.to_numeric(out.get("local_reranker_delta", 0.0), errors="coerce").fillna(0.0)
        selector_prob = pd.to_numeric(out.get("local_reranker_selector_prob", 1.0), errors="coerce").fillna(1.0).clip(0.0, 1.0)
        if bool(rr_cfg.get("local_reranker_selector_enabled", False)):
            topk = int(rr_cfg.get("local_reranker_candidate_topk", 96))
            margin = int(rr_cfg.get("local_reranker_candidate_margin", 48))
            threshold = float(rr_cfg.get("local_reranker_selector_threshold", 0.5))
            base_rank = out.groupby("datetime")["qlib_rank_score"].rank(method="first", ascending=False)
            candidate_mask = (base_rank <= max(1, topk + margin)).astype(float)
            active_mask = ((selector_prob >= threshold).astype(float) * candidate_mask).astype(float)
            out["local_reranker_candidate_mask"] = candidate_mask
            out["local_reranker_active_mask"] = active_mask
            out["final_score"] = pd.to_numeric(out.get("local_reranker_base_score", out["qlib_rank_score"]), errors="coerce").fillna(out["qlib_rank_score"]) + active_mask * out["local_reranker_delta"]
        else:
            out["final_score"] = pd.to_numeric(out.get("local_reranker_final_score", out["qlib_rank_score"]), errors="coerce").fillna(out["qlib_rank_score"])
        out.attrs["residual_rank_deep_cfg"] = rr_cfg
        out["backbone"] = fit.backbone
        return out
    if bool(rr_cfg.get("retrieval_gate_enabled", False)):
        out["retrieval_delta"] = pd.to_numeric(out.get("retrieval_delta", 0.0), errors="coerce").fillna(0.0)
        if "retrieval_gate_probs_0" in out.columns:
            out["retrieval_retrieve_prob"] = pd.to_numeric(out.get("retrieval_gate_probs_0", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
            out["retrieval_abstain_prob"] = pd.to_numeric(out.get("retrieval_gate_probs_1", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
            out["retrieval_base_only_prob"] = pd.to_numeric(out.get("retrieval_gate_probs_2", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        else:
            out["retrieval_retrieve_prob"] = pd.to_numeric(out.get("retrieval_retrieve_prob", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
            out["retrieval_abstain_prob"] = pd.to_numeric(out.get("retrieval_abstain_prob", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
            out["retrieval_base_only_prob"] = pd.to_numeric(out.get("retrieval_base_only_prob", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        out["final_score"] = pd.to_numeric(out.get("retrieval_gate_final_score", out["qlib_rank_score"]), errors="coerce").fillna(out["qlib_rank_score"])
        out.attrs["residual_rank_deep_cfg"] = rr_cfg
        out["backbone"] = fit.backbone
        return out
    if bool(rr_cfg.get("basecorrector_enabled", False)):
        out["basecorrector_alpha"] = pd.to_numeric(out.get("basecorrector_alpha", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
        out["basecorrector_delta"] = pd.to_numeric(out.get("basecorrector_delta", 0.0), errors="coerce").fillna(0.0)
        out["final_score"] = pd.to_numeric(out.get("basecorrector_final_score", out["qlib_rank_score"]), errors="coerce").fillna(out["qlib_rank_score"])
    out.attrs["residual_rank_deep_cfg"] = rr_cfg
    out["backbone"] = fit.backbone
    return out


def apply_residual_rank_tcn(df: pd.DataFrame, fit: ResidualRankFit, cfg: dict[str, Any]) -> pd.DataFrame:
    return apply_residual_rank_deep(df, fit, cfg)


def daily_rankic(df: pd.DataFrame, pred_col: str, *, min_rows: int = 3) -> pd.Series:
    vals = {}
    for dt, g in df.groupby("datetime"):
        g = g.dropna(subset=["target", pred_col])
        if len(g) < min_rows or g[pred_col].nunique() < 2:
            continue
        corr = g["target"].corr(g[pred_col], method="spearman")
        if pd.notna(corr):
            vals[pd.Timestamp(dt)] = float(corr)
    return pd.Series(vals, dtype=float).sort_index()


def _scope_mask(df: pd.DataFrame, scope_col: str | None) -> pd.Series:
    if not scope_col:
        return pd.Series(True, index=df.index)
    if scope_col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[scope_col].eq(True)


def _resolve_fixed_lambda(rr_cfg: dict[str, Any], model_name: str) -> float | None:
    fixed = rr_cfg.get("fixed_lambdas", {})
    if isinstance(fixed, dict) and model_name in fixed:
        return float(fixed[model_name])
    return None


def _fused_residual_component(df: pd.DataFrame, rr_cfg: dict[str, Any]) -> pd.Series:
    if bool(rr_cfg.get("multiscale_rank_moe_in_fusion", False)):
        moe = pd.to_numeric(df.get("multiscale_rank_moe_component", 0.0), errors="coerce").fillna(0.0)
        moe_alpha = float(rr_cfg.get("multiscale_rank_moe_alpha", 1.0))
        moe_alpha = float(np.clip(moe_alpha, 0.0, 1.0))
        mode = str(rr_cfg.get("fusion_mode", "raw"))
        if mode == "rank":
            raw = pd.to_numeric(df.get("raw_residual_score", 0.0), errors="coerce").fillna(0.0)
            ranked = df.assign(_raw_resid=raw).groupby("datetime")["_raw_resid"].transform(daily_rank_score)
            ranked = pd.to_numeric(ranked, errors="coerce").fillna(0.0)
        else:
            ranked = pd.to_numeric(df.get("residual_score", 0.0), errors="coerce").fillna(0.0)
        weight = pd.to_numeric(df.get("residual_shrinkage_weight", 1.0), errors="coerce").fillna(1.0)
        mixed = moe_alpha * moe + (1.0 - moe_alpha) * ranked
        return mixed * weight
    mode = str(rr_cfg.get("fusion_mode", "raw"))
    if mode == "rank":
        raw = pd.to_numeric(df.get("raw_residual_score", 0.0), errors="coerce").fillna(0.0)
        ranked = df.assign(_raw_resid=raw).groupby("datetime")["_raw_resid"].transform(daily_rank_score)
        ranked = pd.to_numeric(ranked, errors="coerce").fillna(0.0)
        weight = pd.to_numeric(df.get("residual_shrinkage_weight", 1.0), errors="coerce").fillna(1.0)
        return ranked * weight
    return pd.to_numeric(df.get("residual_score", 0.0), errors="coerce").fillna(0.0)


def _multiscale_rank_moe_component(df: pd.DataFrame) -> pd.Series:
    expert_cols = [
        c
        for c in df.columns
        if c.startswith("chart_expert_score_") and c[len("chart_expert_score_"):].isdigit()
    ]
    router_cols = [c for c in df.columns if c.startswith("chart_router_w")]
    if not expert_cols or len(expert_cols) != len(router_cols):
        return pd.Series(0.0, index=df.index, dtype=float)
    expert_cols = sorted(expert_cols, key=lambda x: int(x.rsplit("_", 1)[-1]))
    router_cols = sorted(router_cols, key=lambda x: int(x.rsplit("w", 1)[-1]))
    parts: list[pd.Series] = []
    for expert_col, router_col in zip(expert_cols, router_cols):
        raw = pd.to_numeric(df.get(expert_col), errors="coerce").fillna(0.0)
        ranked = df.assign(_expert_raw=raw).groupby("datetime")["_expert_raw"].transform(daily_rank_score)
        ranked = pd.to_numeric(ranked, errors="coerce").fillna(0.0)
        weight = pd.to_numeric(df.get(router_col), errors="coerce").fillna(0.0)
        parts.append(ranked * weight)
    if not parts:
        return pd.Series(0.0, index=df.index, dtype=float)
    return sum(parts).astype(float)


def _samplewise_base_moe_gate(df: pd.DataFrame, rr_cfg: dict[str, Any]) -> pd.Series:
    if "preference_gate" in df.columns:
        gate = pd.to_numeric(df.get("preference_gate"), errors="coerce").fillna(0.0)
        gate_floor = float(rr_cfg.get("samplewise_gate_floor", 0.05))
        gate_cap = float(rr_cfg.get("samplewise_gate_cap", 0.95))
        return gate.clip(gate_floor, gate_cap)
    router_max = pd.to_numeric(df.get("chart_router_max_weight", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    entropy = pd.to_numeric(df.get("chart_router_entropy", 0.0), errors="coerce").fillna(0.0)
    entropy_scale = float(rr_cfg.get("samplewise_gate_entropy_scale", 1.10))
    entropy_term = 1.0 - (entropy / max(entropy_scale, 1e-6)).clip(0.0, 1.0)
    conf = pd.to_numeric(df.get("memory_confidence", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
    event = df.get("event_type", pd.Series("", index=df.index)).fillna("").astype(str).ne("").astype(float)
    event = event * df.get("event_type", pd.Series("", index=df.index)).fillna("").astype(str).ne("unknown").astype(float)
    gate = (
        float(rr_cfg.get("samplewise_gate_router_weight", 0.45)) * router_max
        + float(rr_cfg.get("samplewise_gate_entropy_weight", 0.25)) * entropy_term
        + float(rr_cfg.get("samplewise_gate_conf_weight", 0.20)) * conf
        + float(rr_cfg.get("samplewise_gate_event_weight", 0.10)) * event
    )
    gate = gate.clip(0.0, 1.0)
    gate_floor = float(rr_cfg.get("samplewise_gate_floor", 0.05))
    gate_cap = float(rr_cfg.get("samplewise_gate_cap", 0.95))
    return gate.clip(gate_floor, gate_cap)


def _subpopulation_moe_mask(df: pd.DataFrame, rr_cfg: dict[str, Any]) -> pd.Series:
    event = df.get("event_type", pd.Series("", index=df.index)).fillna("").astype(str)
    is_event = event.ne("") & event.ne("unknown")
    conf = pd.to_numeric(df.get("memory_confidence", 0.0), errors="coerce").fillna(0.0)
    router_max = pd.to_numeric(df.get("chart_router_max_weight", 0.0), errors="coerce").fillna(0.0)
    entropy = pd.to_numeric(df.get("chart_router_entropy", 0.0), errors="coerce").fillna(0.0)
    entropy_norm = 1.0 - (entropy / max(float(rr_cfg.get("subpop_entropy_scale", 1.10)), 1e-6)).clip(0.0, 1.0)
    conf_thr = float(rr_cfg.get("subpop_conf_threshold", 0.45))
    router_thr = float(rr_cfg.get("subpop_router_threshold", 0.34))
    entropy_thr = float(rr_cfg.get("subpop_entropy_threshold", 0.00))
    mask = is_event & (conf >= conf_thr) & (router_max >= router_thr) & (entropy_norm >= entropy_thr)
    return mask.astype(float)


def select_lambda(
    validation_df: pd.DataFrame,
    cfg: dict[str, Any],
    fold_name: str,
    *,
    model_name: str = "residual_rank_tcn",
    selection_scope: str | None = None,
    activation_scope: str | None = None,
) -> tuple[float, pd.DataFrame]:
    rr_cfg = _deep_cfg(cfg)
    fixed_lambda = _resolve_fixed_lambda(rr_cfg, model_name)
    if fixed_lambda is not None:
        row = {
            "fold": fold_name,
            "model": model_name,
            "selection_scope": selection_scope or "scope_all",
            "activation_scope": activation_scope or "scope_all",
            "lambda": float(fixed_lambda),
            "n_days": int(0),
            "base_rankic_mean": float("nan"),
            "model_rankic_mean": float("nan"),
            "delta_rankic_mean": float("nan"),
            "eligible": True,
            "selected": True,
            "fixed_lambda": True,
        }
        return float(fixed_lambda), pd.DataFrame([row])
    lambda_grid = [float(x) for x in rr_cfg.get("lambda_grid", [0.0, 0.05, 0.10, 0.15, 0.20])]
    default_lambda = float(rr_cfg.get("default_lambda", 0.10))
    min_validation_days = int(rr_cfg.get("min_validation_days", 20))
    rows = []
    chosen = default_lambda
    best_delta = -float("inf")
    eligible_any = False
    selection_mask = _scope_mask(validation_df, selection_scope)
    base_df = validation_df.loc[selection_mask].copy()
    base = daily_rankic(base_df, "qlib_rank_score")
    for lam in lambda_grid:
        tmp = _apply_lambda(validation_df, lam, model_name=model_name, activation_scope=activation_scope)
        tmp = tmp.loc[selection_mask].copy()
        model = daily_rankic(tmp, "final_score")
        aligned = pd.DataFrame({"base_rankic": base, "model_rankic": model}).dropna()
        aligned["delta_rankic"] = aligned["model_rankic"] - aligned["base_rankic"]
        mean_delta = float(aligned["delta_rankic"].mean()) if not aligned.empty else float("nan")
        eligible = len(aligned) >= min_validation_days
        rows.append(
            {
                "fold": fold_name,
                "model": model_name,
                "selection_scope": selection_scope or "scope_all",
                "activation_scope": activation_scope or "scope_all",
                "lambda": lam,
                "n_days": int(len(aligned)),
                "base_rankic_mean": float(aligned["base_rankic"].mean()) if not aligned.empty else float("nan"),
                "model_rankic_mean": float(aligned["model_rankic"].mean()) if not aligned.empty else float("nan"),
                "delta_rankic_mean": mean_delta,
                "eligible": bool(eligible),
            }
        )
        if eligible and pd.notna(mean_delta):
            eligible_any = True
            if mean_delta > best_delta + 1e-12:
                best_delta = mean_delta
                chosen = lam
    if not eligible_any and default_lambda in lambda_grid:
        chosen = default_lambda
    table = pd.DataFrame(rows)
    if not table.empty:
        table["selected"] = table["lambda"].eq(chosen)
    return float(chosen), table


def _apply_lambda(df: pd.DataFrame, lam: float, model_name: str, *, activation_scope: str | None = None) -> pd.DataFrame:
    out = df.copy()
    rr_cfg = _deep_cfg({"residual_rank_deep": out.attrs.get("residual_rank_deep_cfg", {})}) if "residual_rank_deep_cfg" in out.attrs else {"fusion_mode": "raw"}
    mask = _scope_mask(out, activation_scope)
    out["lambda"] = np.where(mask, float(lam), 0.0)
    base_score = pd.to_numeric(out.get("qlib_rank_score", 0.0), errors="coerce").fillna(0.0)
    if model_name == "qlib_alpha158":
        out["final_score"] = base_score
        out["model"] = model_name
        out["activation_scope"] = activation_scope or "scope_all"
        required_scope_inputs = {"y_pred", "base_pred", "event_type", "impact_direction", "impact_horizon", "n_matches", "residual_tstat", "memory_confidence", "residual_significant", "high_quality", "activated"}
        if required_scope_inputs.issubset(out.columns):
            return add_scope_columns(out)
        return out
    if bool(rr_cfg.get("local_reranker_enabled", False)) and "final_score" in out.columns:
        out["model"] = model_name
        out["activation_scope"] = activation_scope or "scope_all"
        required_scope_inputs = {"y_pred", "base_pred", "event_type", "impact_direction", "impact_horizon", "n_matches", "residual_tstat", "memory_confidence", "residual_significant", "high_quality", "activated"}
        if required_scope_inputs.issubset(out.columns):
            return add_scope_columns(out)
        return out
    if bool(rr_cfg.get("basecorrector_enabled", False)) and "final_score" in out.columns:
        out["model"] = model_name
        out["activation_scope"] = activation_scope or "scope_all"
        required_scope_inputs = {"y_pred", "base_pred", "event_type", "impact_direction", "impact_horizon", "n_matches", "residual_tstat", "memory_confidence", "residual_significant", "high_quality", "activated"}
        if required_scope_inputs.issubset(out.columns):
            return add_scope_columns(out)
        return out
    if bool(rr_cfg.get("multiscale_rank_moe_in_fusion", False)):
        out["multiscale_rank_moe_component"] = _multiscale_rank_moe_component(out)
    if "fused_residual_component" not in out.columns:
        out["fused_residual_component"] = _fused_residual_component(out, rr_cfg)
    elif bool(rr_cfg.get("multiscale_rank_moe_in_fusion", False)):
        out["fused_residual_component"] = _fused_residual_component(out, rr_cfg)
    moe_final = base_score + out["lambda"] * out["fused_residual_component"]
    if bool(rr_cfg.get("samplewise_rankscore_gate_enabled", False)):
        out["samplewise_base_moe_gate"] = _samplewise_base_moe_gate(out, rr_cfg)
        moe_rank_score = out.groupby("datetime")["multiscale_rank_moe_component"].transform(daily_rank_score)
        moe_rank_score = pd.to_numeric(moe_rank_score, errors="coerce").fillna(0.0)
        out["moe_rank_score"] = moe_rank_score
        if bool(rr_cfg.get("subpopulation_moe_enabled", False)):
            switch = _subpopulation_moe_mask(out, rr_cfg)
            out["preference_switch"] = switch
            out["final_score"] = (1.0 - switch) * base_score + switch * moe_rank_score
        elif bool(rr_cfg.get("defer_gate_enabled", False)):
            defer_gate = pd.to_numeric(out.get("defer_gate", 0.0), errors="coerce").fillna(0.0).clip(0.0, 1.0)
            out["defer_gate"] = defer_gate
            defer_threshold = float(rr_cfg.get("defer_gate_threshold", 0.5))
            switch = (defer_gate >= defer_threshold).astype(float)
            out["preference_switch"] = switch
            out["final_score"] = (1.0 - switch) * base_score + switch * moe_rank_score
        elif bool(rr_cfg.get("binary_switch_gate_enabled", False)):
            switch = (out["samplewise_base_moe_gate"] >= 0.5).astype(float)
            out["preference_switch"] = switch
            out["final_score"] = (1.0 - switch) * base_score + switch * moe_rank_score
        else:
            out["final_score"] = (1.0 - out["samplewise_base_moe_gate"]) * base_score + out["samplewise_base_moe_gate"] * moe_rank_score
    elif bool(rr_cfg.get("samplewise_base_moe_gate_enabled", False)):
        out["samplewise_base_moe_gate"] = _samplewise_base_moe_gate(out, rr_cfg)
        out["final_score"] = (1.0 - out["samplewise_base_moe_gate"]) * base_score + out["samplewise_base_moe_gate"] * moe_final
    else:
        out["final_score"] = moe_final
    out["model"] = model_name
    out["activation_scope"] = activation_scope or "scope_all"
    required_scope_inputs = {"y_pred", "base_pred", "event_type", "impact_direction", "impact_horizon", "n_matches", "residual_tstat", "memory_confidence", "residual_significant", "high_quality", "activated"}
    if required_scope_inputs.issubset(out.columns):
        return add_scope_columns(out)
    return out


def evaluate_predictions(pred: pd.DataFrame, *, cfg: dict[str, Any], horizon: int, split: str, model_col: str = "final_score") -> tuple[pd.DataFrame, pd.DataFrame]:
    rank_cfg = cfg.get("rankic", {})
    lag = max(horizon - 1, 0) if rank_cfg.get("newey_west_lag") is None else int(rank_cfg["newey_west_lag"])
    block = horizon + 5 if rank_cfg.get("block_size") is None else int(rank_cfg["block_size"])
    rows = []
    daily_rows = []
    for model_name, g_model in pred.groupby("model"):
        for scope in SCOPES:
            g = g_model[g_model[scope].eq(True)] if scope in g_model.columns else g_model.iloc[0:0]
            base_ic = daily_rankic(g, "qlib_rank_score")
            model_ic = daily_rankic(g, model_col)
            raw_ic = daily_rankic(g, "raw_residual_score") if "raw_residual_score" in g.columns else pd.Series(dtype=float)
            daily = pd.DataFrame({"base_rankic": base_ic, "model_rankic": model_ic}).dropna()
            daily["delta_rankic"] = daily["model_rankic"] - daily["base_rankic"]
            raw_mean = float(raw_ic.mean()) if not raw_ic.empty else float("nan")
            model_mean = float(daily["model_rankic"].mean()) if not daily.empty else float("nan")
            if not daily.empty:
                tmp = daily.reset_index().rename(columns={"index": "datetime"})
                tmp["model"] = model_name
                tmp["scope"] = scope
                daily_rows.append(tmp)
            inf = infer_daily_delta(
                daily["delta_rankic"] if not daily.empty else [],
                nw_lag=lag,
                block_size=block,
                num_bootstrap=int(rank_cfg.get("bootstrap_samples", 500)),
                num_permutations=int(rank_cfg.get("permutations", 500)),
                seed=int(cfg.get("seed", 42)),
            )
            rows.append(
                {
                    "split": split,
                    "model": model_name,
                    "scope": scope,
                    "n_rows": int(len(g)),
                    "n_days": int(inf.n),
                    "base_rankic_mean": float(daily["base_rankic"].mean()) if not daily.empty else float("nan"),
                    "model_rankic_mean": float(daily["model_rankic"].mean()) if not daily.empty else float("nan"),
                    "delta_rankic_mean": inf.mean,
                    "nw_t": inf.nw_t,
                    "nw_p": inf.nw_p,
                    "bootstrap_ci_low": inf.bootstrap_ci_low,
                    "bootstrap_ci_high": inf.bootstrap_ci_high,
                    "sign_p": inf.sign_p,
                    "perm_p": inf.perm_p,
                    "raw_rankic_mean": raw_mean,
                    "retention_ratio": model_mean / raw_mean if pd.notna(raw_mean) and abs(raw_mean) > 1e-12 and pd.notna(model_mean) else float("nan"),
                    "override_rate": (
                        float((pd.to_numeric(g.get("basecorrector_alpha", 0.0), errors="coerce").fillna(0.0) > 0.05).mean())
                        if "basecorrector_alpha" in g.columns
                        else float((pd.to_numeric(g.get("local_reranker_active_mask", 0.0), errors="coerce").fillna(0.0) > 0.5).mean())
                        if "local_reranker_active_mask" in g.columns
                        else float("nan")
                    ),
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["fdr_p"] = benjamini_hochberg(out["nw_p"])
    daily_out = pd.concat(daily_rows, ignore_index=True) if daily_rows else pd.DataFrame()
    return out, daily_out


def portfolio_summary(pred: pd.DataFrame, *, score_col: str, cfg: dict[str, Any]) -> pd.DataFrame:
    rows = []
    p_cfg = cfg.get("portfolio", {})
    n_groups = int(p_cfg.get("n_groups", 5))
    min_rows = int(p_cfg.get("min_rows_per_day", 4))
    for model, g_model in pred.groupby("model"):
        for scope in ["scope_all", "scope_event", "scope_reliable_event", "scope_activated"]:
            scoped = g_model[g_model[scope].eq(True)] if scope in g_model.columns else g_model.iloc[0:0]
            for cost in p_cfg.get("costs_bps", [0, 10, 50]):
                daily = []
                for dt, g in scoped.groupby("datetime"):
                    g = g.dropna(subset=["target", score_col]).copy()
                    if len(g) < min_rows or g[score_col].nunique() < 2:
                        continue
                    groups = max(2, min(n_groups, len(g) // 2))
                    ranks = g[score_col].rank(method="first")
                    g["bucket"] = pd.qcut(ranks, groups, labels=False, duplicates="drop")
                    if g["bucket"].nunique() < 2:
                        continue
                    gross = float(g[g["bucket"].eq(g["bucket"].max())]["target"].mean() - g[g["bucket"].eq(g["bucket"].min())]["target"].mean())
                    daily.append({"datetime": dt, "gross": gross, "net": gross - 2.0 * float(cost) / 1e4})
                d = pd.DataFrame(daily)
                net = d["net"] if not d.empty else pd.Series(dtype=float)
                gross = d["gross"] if not d.empty else pd.Series(dtype=float)
                rows.append(
                    {
                        "model": model,
                        "scope": scope,
                        "cost_bps": float(cost),
                        "n_days": int(len(d)),
                        "gross_return": cumulative_return(gross),
                        "net_return": cumulative_return(net),
                        "sharpe": sharpe_ratio(net),
                        "max_drawdown": max_drawdown(net),
                        "hit_rate": float((net > 0).mean()) if len(net) else float("nan"),
                    }
                )
    return pd.DataFrame(rows)


def default_model_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    rr_cfg = _deep_cfg(cfg)
    backbone = str(rr_cfg.get("backbone", "tcn"))
    suffix = "tcn" if backbone.startswith("tcn") else ("patchtst" if (backbone.startswith("patchtst") or backbone.startswith("dynamic_patchtst")) else "chart")
    specs = [{"model_name": f"residual_rank_{suffix}_price_only", "selection_scope": None, "activation_scope": None}]
    if str(rr_cfg.get("context_features", "price_only")) != "price_only":
        specs.append({"model_name": f"residual_rank_{suffix}_event_memory", "selection_scope": None, "activation_scope": None})
    if str(rr_cfg.get("curriculum", "plain")) != "plain":
        specs.append({"model_name": f"residual_rank_{suffix}_event_memory_curriculum", "selection_scope": None, "activation_scope": None})
    return specs


def output_prefix(backbone: str) -> str:
    if backbone.startswith("tcn"):
        return "residual_rank_tcn"
    if backbone.startswith("patchtst") or backbone.startswith("dynamic_patchtst"):
        return "residual_rank_patchtst"
    return "residual_rank_chart"


def _unique_columns(cols: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for col in cols:
        if col in seen:
            continue
        seen.add(col)
        out.append(col)
    return out


def run(cfg: dict[str, Any], horizon: int, universe: str = "csi300") -> None:
    _set_seed(int(cfg.get("seed", 0)))
    rr_cfg = _deep_cfg(cfg)
    device = require_cuda_device(rr_cfg)
    prefix = str(rr_cfg.get("output_prefix") or output_prefix(str(rr_cfg.get("backbone", "tcn"))))
    results_dir = Path(cfg["paths"].get("results_dir", "results").format(universe=universe))
    ensure_dir(results_dir)
    log.info(
        "run_start prefix=%s backbone=%s universe=%s horizon=%s results_dir=%s",
        prefix,
        rr_cfg.get("backbone", "tcn"),
        universe,
        horizon,
        results_dir,
    )
    panel, feature_cols, context_cols, chart_cols = build_panel(cfg, horizon, universe)
    panel_cols = _unique_columns(
        [
            "datetime",
            "instrument",
            "target",
            "base_pred",
            "qlib_rank_score",
            "target_rank",
            "residual_rank_target",
            "quality_tier",
            "sample_quality_score",
            "chart_available",
            "chart_embedding_source",
            "model_context_enabled",
            "data_recipe_name",
        ]
        + feature_cols
        + context_cols
        + chart_cols
    )
    write_parquet(
        panel[panel_cols],
        results_dir / f"{prefix}_panel_h{horizon}.parquet",
    )
    folds = cfg.get("walk_forward", {}).get("folds", [])
    purge_days = int(cfg.get("walk_forward", {}).get("purge_days", horizon))
    embargo_days = int(cfg.get("walk_forward", {}).get("embargo_days", horizon))
    write_table(purge_embargo_audit(folds, purge_days=purge_days, embargo_days=embargo_days), results_dir / f"{prefix}_purge_embargo_audit_h{horizon}.csv")

    pred_rows = []
    fit_rows = []
    lambda_rows = []
    for fold in folds:
        train_raw = filter_dates(panel, end=fold["train_end"])
        val_raw = filter_dates(panel, fold["validation_start"], fold["validation_end"])
        test_raw = filter_dates(panel, fold["test_start"], fold["test_end"])
        if train_raw.empty or val_raw.empty or test_raw.empty:
            log.info(
                "fold_skip prefix=%s fold=%s train=%s val=%s test=%s",
                prefix,
                fold["name"],
                len(train_raw),
                len(val_raw),
                len(test_raw),
            )
            continue
        log.info(
            "fold_start prefix=%s fold=%s train=%s val=%s test=%s",
            prefix,
            fold["name"],
            len(train_raw),
            len(val_raw),
            len(test_raw),
        )
        fit = fit_residual_rank_deep(train_raw, val_raw, feature_cols, cfg, context_cols=context_cols, chart_cols=chart_cols)
        val_pred = apply_residual_rank_deep(val_raw, fit, cfg)
        test_pred = apply_residual_rank_deep(test_raw, fit, cfg)
        variant_specs = list(rr_cfg.get("variant_specs", [])) or default_model_specs(cfg)
        qlib = _apply_lambda(test_pred, 0.0, "qlib_alpha158")
        qlib["fold"] = fold["name"]
        pred_rows.append(qlib)
        fit_summary_row = {
            "fold": fold["name"],
            "backbone": fit.backbone,
            "best_epoch": fit.best_epoch,
            "best_val_residual_rankic": fit.best_val_rankic,
            "train_rows": int(len(train_raw)),
            "validation_rows": int(len(val_raw)),
            "test_rows": int(len(test_raw)),
            "context_enabled": bool(context_cols),
            "chart_enabled": bool(chart_cols),
        }
        for spec in variant_specs:
            selected_lambda, lambda_table = select_lambda(
                val_pred,
                cfg,
                fold["name"],
                model_name=spec["model_name"],
                selection_scope=spec.get("selection_scope"),
                activation_scope=spec.get("activation_scope"),
            )
            lambda_rows.append(lambda_table)
            frame = _apply_lambda(test_pred, selected_lambda, spec["model_name"], activation_scope=spec.get("activation_scope"))
            frame["fold"] = fold["name"]
            pred_rows.append(frame)
            fit_summary_row[f"{spec['model_name']}_lambda"] = selected_lambda
        raw_only = test_pred.copy()
        if bool(rr_cfg.get("multiscale_rank_moe_in_fusion", False)):
            raw_only["multiscale_rank_moe_component"] = _multiscale_rank_moe_component(raw_only)
        raw_only["lambda"] = 1.0
        if bool(rr_cfg.get("basecorrector_enabled", False)):
            raw_only["final_score"] = pd.to_numeric(raw_only.get("raw_residual_score", 0.0), errors="coerce").fillna(0.0)
        elif bool(rr_cfg.get("local_reranker_enabled", False)):
            raw_only["final_score"] = pd.to_numeric(raw_only.get("local_reranker_final_score", raw_only["qlib_rank_score"]), errors="coerce").fillna(raw_only["qlib_rank_score"])
        else:
            raw_only["final_score"] = raw_only["residual_score"]
        raw_only["model"] = f"{prefix}_raw_only"
        raw_only["activation_scope"] = "scope_all"
        raw_only = add_scope_columns(raw_only)
        raw_only["fold"] = fold["name"]
        pred_rows.append(raw_only)
        fit_rows.append(fit_summary_row)
        log.info(
            "fold_finished prefix=%s fold=%s best_epoch=%s best_val_rankic=%.6f prediction_rows=%s",
            prefix,
            fold["name"],
            fit.best_epoch,
            fit.best_val_rankic,
            len(test_pred),
        )

    predictions = pd.concat(pred_rows, ignore_index=True, sort=False) if pred_rows else pd.DataFrame()
    write_parquet(predictions, results_dir / f"{prefix}_predictions_h{horizon}.parquet")
    eval_df, daily = evaluate_predictions(predictions, cfg=cfg, horizon=horizon, split="purged_walk_forward")
    write_table(eval_df, results_dir / f"{prefix}_eval_h{horizon}.csv", results_dir / f"{prefix}_eval_h{horizon}.md")
    write_parquet(daily, results_dir / f"{prefix}_daily_rankic_h{horizon}.parquet")
    portfolio = portfolio_summary(predictions, score_col="final_score", cfg=cfg)
    write_table(portfolio, results_dir / f"{prefix}_portfolio_h{horizon}.csv", results_dir / f"{prefix}_portfolio_h{horizon}.md")
    fit_df = pd.DataFrame(fit_rows)
    write_table(fit_df, results_dir / f"{prefix}_fit_summary_h{horizon}.csv", results_dir / f"{prefix}_fit_summary_h{horizon}.md")
    lambda_df = pd.concat(lambda_rows, ignore_index=True) if lambda_rows else pd.DataFrame()
    write_table(lambda_df, results_dir / f"{prefix}_lambda_selection_h{horizon}.csv", results_dir / f"{prefix}_lambda_selection_h{horizon}.md")
    frozen = filter_dates(predictions, cfg["splits"]["final_test_start"], cfg["splits"]["final_test_end"])
    frozen_eval, _ = evaluate_predictions(frozen, cfg=cfg, horizon=horizon, split="frozen_2024")
    write_table(frozen_eval, results_dir / f"{prefix}_frozen_2024_h{horizon}.csv", results_dir / f"{prefix}_frozen_2024_h{horizon}.md")

    report = [
        f"# {prefix} Report",
        "",
        "This experiment trains a unified residual-rank deep runner with interchangeable backbones.",
        "",
        "## Residual target",
        "`residual_rank_target = target_rank - qlib_rank_score`",
        "",
        "## Backbone",
        str(rr_cfg.get("backbone", "tcn")),
        "",
        "## Curriculum",
        str(rr_cfg.get("curriculum", "plain")),
        "",
        "## Fit summary",
        fit_df.to_markdown(index=False) if not fit_df.empty else "_No rows._",
        "",
        "## Lambda selection",
        lambda_df.to_markdown(index=False) if not lambda_df.empty else "_No rows._",
        "",
        "## Purged walk-forward RankIC",
        eval_df.to_markdown(index=False) if not eval_df.empty else "_No rows._",
        "",
        "## Frozen 2024 RankIC",
        frozen_eval.to_markdown(index=False) if not frozen_eval.empty else "_No rows._",
    ]
    dyn_cols = [
        c
        for c in [
            "dynamic_effective_len",
            "dynamic_adjusted_len",
            "dynamic_gate_tau",
            "dynamic_gate_mean",
            "predicted_horizon",
            "chart_time_gate",
            "chart_gate_tau",
            "chart_predicted_horizon",
            "chart_router_entropy",
            "chart_router_max_weight",
            "chart_router_w0",
            "chart_router_w1",
            "chart_router_w2",
            "chart_scale_gate_0",
            "chart_scale_gate_1",
            "chart_scale_gate_2",
            "basecorrector_alpha",
            "basecorrector_delta_raw",
            "basecorrector_delta",
            "basecorrector_base_score",
            "basecorrector_final_score",
            "local_reranker_raw",
            "local_reranker_delta",
            "local_reranker_selector_raw",
            "local_reranker_selector_prob",
            "local_reranker_candidate_mask",
            "local_reranker_active_mask",
            "local_reranker_base_score",
            "local_reranker_final_score",
        ]
        if c in predictions.columns
    ]
    if dyn_cols:
        dyn_summary = predictions[predictions["model"].ne("qlib_alpha158")][dyn_cols].describe().to_markdown() if not predictions.empty else "_No rows._"
        report.extend([
            "",
            "## Dynamic Time Diagnostics",
            dyn_summary,
        ])
    if {"basecorrector_alpha", "basecorrector_delta"}.issubset(predictions.columns):
        basecorrector_summary = (
            predictions[predictions["model"].ne("qlib_alpha158")][["basecorrector_alpha", "basecorrector_delta"]]
            .describe()
            .to_markdown()
            if not predictions.empty
            else "_No rows._"
        )
        report.extend([
            "",
            "## BaseCorrector Diagnostics",
            basecorrector_summary,
        ])
    (results_dir / f"{prefix}_report_h{horizon}.md").write_text("\n".join(report), encoding="utf-8")
    meta = {
        "horizon": horizon,
        "universe": universe,
        "num_features": len(feature_cols),
        "features": feature_cols,
        "context_cols": context_cols,
        "chart_cols": chart_cols,
        "device": device,
        "backbone": rr_cfg.get("backbone", "tcn"),
        "curriculum": rr_cfg.get("curriculum", "plain"),
        "lambda_grid": rr_cfg.get("lambda_grid", [0.0, 0.05, 0.10, 0.15, 0.20]),
        "basecorrector_enabled": bool(rr_cfg.get("basecorrector_enabled", False)),
    }
    if dyn_cols and not predictions.empty:
        meta["dynamic_time_diagnostics"] = {
            col: {
                "mean": float(pd.to_numeric(predictions.loc[predictions["model"].ne("qlib_alpha158"), col], errors="coerce").mean()),
                "std": float(pd.to_numeric(predictions.loc[predictions["model"].ne("qlib_alpha158"), col], errors="coerce").std()),
            }
            for col in dyn_cols
        }
    (results_dir / f"{prefix}_metadata_h{horizon}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    log.info(
        "run_finished prefix=%s horizon=%s predictions=%s eval_rows=%s portfolio_rows=%s results_dir=%s",
        prefix,
        horizon,
        len(predictions),
        len(eval_df),
        len(portfolio),
        results_dir,
    )
    local_reranker_aux_weight = float(rr_cfg.get("local_reranker_aux_weight", 0.05))
    local_reranker_delta_weight = float(rr_cfg.get("local_reranker_delta_weight", 0.01))
