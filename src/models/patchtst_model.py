"""
Module: src/models/patchtst_model.py

Reference:
- Repository: yuqinie98/PatchTST (Apache-2.0)
- URL: https://github.com/yuqinie98/PatchTST
- Paper: Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting
  with Transformers", ICLR 2023 (https://arxiv.org/abs/2211.14730)
- License: Apache-2.0
- Usage: REFERENCE ONLY — no source code copied. We re-implement the two key
  ideas from the paper using PyTorch standard public API:
    1) Channel-Independent: each variable (channel) is processed by the SAME
       transformer encoder, separately.
    2) Patching: split the length-L window into N = (L - P) / S + 1 patches
       of size P with stride S; project each patch with a linear layer.
- Adaptation:
  * Sequence-to-one (we predict ONE scalar — the realised future return — not
    a long horizon series).
  * Light-weight default config tuned for stock-feature windows (T≈30, F≈10).
  * Same load/save convention as `LSTMModel` so the multi-agent runner can
    swap backbones via config.

V1 → V2 upgrade: this module replaces the V1 NotImplementedError stub.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "PatchTSTModel requires PyTorch. Install via `pip install -e .[v2]` "
            "or `pip install torch>=2.1`."
        ) from exc


@dataclass
class PatchTSTConfig:
    input_size: int = 8        # n_features (set from data)
    seq_len: int = 30          # L
    patch_len: int = 6         # P
    stride: int = 3            # S
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 128
    dropout: float = 0.1
    learning_rate: float = 5e-4
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 5
    device: str = "cpu"
    seed: int = 42


class PatchTSTModel:
    """Channel-independent patch Transformer regressor (sequence → one return)."""

    def __init__(self, config: Optional[PatchTSTConfig] = None,
                 feature_columns: Optional[List[str]] = None):
        self.config = config or PatchTSTConfig()
        self.feature_columns = list(feature_columns or [])
        self._net = None
        self._fitted = False

    def _build_net(self):
        torch = _require_torch()
        torch.manual_seed(self.config.seed)
        nn = torch.nn
        cfg = self.config
        n_patches = (cfg.seq_len - cfg.patch_len) // cfg.stride + 1
        if n_patches <= 0:
            raise ValueError(f"invalid patch config: L={cfg.seq_len} P={cfg.patch_len} S={cfg.stride}")

        class _PositionalEncoding(nn.Module):
            def __init__(self, d_model: int, max_len: int):
                super().__init__()
                pe = torch.zeros(max_len, d_model)
                position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
                div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
                pe[:, 0::2] = torch.sin(position * div)
                pe[:, 1::2] = torch.cos(position * div)
                self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

            def forward(self, x):
                return x + self.pe[:, : x.size(1)]

        class _PatchTST(nn.Module):
            def __init__(self, cfg: PatchTSTConfig, n_patches: int):
                super().__init__()
                self.cfg = cfg
                self.n_patches = n_patches
                self.patch_embed = nn.Linear(cfg.patch_len, cfg.d_model)
                self.pos_enc = _PositionalEncoding(cfg.d_model, n_patches)
                layer = nn.TransformerEncoderLayer(
                    d_model=cfg.d_model, nhead=cfg.n_heads,
                    dim_feedforward=cfg.d_ff, dropout=cfg.dropout,
                    batch_first=True, activation="gelu",
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=cfg.n_layers)
                self.norm = nn.LayerNorm(cfg.d_model)
                self.head = nn.Linear(cfg.d_model * n_patches, 1)

            def _patchify(self, x):
                # x: (B, T, F) → process each channel independently → (B*F, n_patches, P)
                cfg = self.cfg
                B, T, F = x.shape
                xc = x.permute(0, 2, 1).contiguous().view(B * F, T)             # (B*F, T)
                patches = xc.unfold(dimension=-1, size=cfg.patch_len, step=cfg.stride)
                # patches: (B*F, n_patches, patch_len)
                return patches, B, F

            def forward(self, x):
                patches, B, F = self._patchify(x)               # (B*F, n_patches, P)
                z = self.patch_embed(patches)                    # (B*F, n_patches, d_model)
                z = self.pos_enc(z)
                z = self.encoder(z)                              # (B*F, n_patches, d_model)
                z = self.norm(z)
                z = z.reshape(B * F, -1)                         # (B*F, n_patches * d_model)
                # channel-independent head → average across channels
                y_per_channel = self.head(z).view(B, F)          # (B, F)
                return y_per_channel.mean(dim=-1)                # (B,)

        return _PatchTST(cfg, n_patches)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "PatchTSTModel":
        torch = _require_torch()
        if X_train.ndim != 3:
            raise ValueError(f"X_train must be (N, T, F); got {X_train.shape}")
        self.config.input_size = X_train.shape[-1]
        self.config.seq_len = X_train.shape[1]
        device = torch.device(self.config.device)
        self._net = self._build_net().to(device)
        opt = torch.optim.AdamW(self._net.parameters(),
                                lr=self.config.learning_rate,
                                weight_decay=self.config.weight_decay)
        loss_fn = torch.nn.MSELoss()

        X_t = torch.from_numpy(X_train.astype(np.float32))
        y_t = torch.from_numpy(y_train.astype(np.float32))
        ds = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(ds, batch_size=self.config.batch_size, shuffle=True)

        best_val = float("inf")
        best_state = None
        wait = 0
        for _ in range(self.config.max_epochs):
            self._net.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                pred = self._net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), max_norm=1.0)
                opt.step()
            if X_val is not None and y_val is not None and len(X_val):
                val_mae = float(np.mean(np.abs(self.predict(X_val) - y_val)))
                if val_mae + 1e-9 < best_val:
                    best_val = val_mae
                    best_state = {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= self.config.patience:
                        break
        if best_state is not None:
            self._net.load_state_dict(best_state)
        self._fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        torch = _require_torch()
        if self._net is None:
            raise RuntimeError("model is not fitted")
        self._net.eval()
        device = next(self._net.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(X), self.config.batch_size):
                xb = torch.from_numpy(X[i : i + self.config.batch_size].astype(np.float32)).to(device)
                out.append(self._net(xb).detach().cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.zeros((0,), dtype=np.float32)

    def save(self, path: str) -> None:
        torch = _require_torch()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        if self._net is None:
            raise RuntimeError("nothing to save: model not fitted")
        torch.save(self._net.state_dict(), p)
        p.with_suffix(".json").write_text(
            json.dumps({"config": asdict(self.config),
                        "feature_columns": self.feature_columns},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str) -> "PatchTSTModel":
        torch = _require_torch()
        p = Path(path)
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        cfg = PatchTSTConfig(**meta["config"])
        m = cls(config=cfg, feature_columns=meta["feature_columns"])
        m._net = m._build_net()
        m._net.load_state_dict(torch.load(p, map_location=cfg.device))
        m._net.to(cfg.device)
        m._fitted = True
        return m
