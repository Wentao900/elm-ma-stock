"""
Module: src/models/lstm_model.py

Reference:
- Repository: pytorch/pytorch (BSD-3)
- URL: https://github.com/pytorch/pytorch
- Usage: standard public API only — nn.LSTM, nn.Linear, torch.optim.Adam.
- No source code copied from any reference.

Adaptation:
- Multivariate LSTM that consumes the (window, n_features) tensors produced
  by `src/models/sequence_dataset.py` and predicts the realised future return.
- Channel-first batching (batch, seq, feature) — PyTorch default.
- Standard MSE loss + early stopping on the validation MAE.
- Loads / saves via torch.save (state_dict only, plus a JSON sidecar with
  hyperparameters), so a missing torch on the inference side still raises a
  clean RuntimeError instead of pickle-related crashes.

V1 → V2 upgrade: this module replaces the V1 NotImplementedError stub.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _require_torch():
    try:
        import torch
        return torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "LSTMModel requires PyTorch. Install via `pip install -e .[v2]` "
            "or `pip install torch>=2.1`."
        ) from exc


@dataclass
class LSTMConfig:
    input_size: int = 8
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    bidirectional: bool = False
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 256
    max_epochs: int = 30
    patience: int = 5
    device: str = "cpu"
    seed: int = 42


class LSTMModel:
    """Multivariate sequence-to-one LSTM regressor."""

    def __init__(self, config: Optional[LSTMConfig] = None,
                 feature_columns: Optional[List[str]] = None):
        self.config = config or LSTMConfig()
        self.feature_columns = list(feature_columns or [])
        self._net = None  # type: ignore[assignment]
        self._fitted = False

    def _build_net(self):
        torch = _require_torch()
        torch.manual_seed(self.config.seed)
        nn = torch.nn

        class _Net(nn.Module):
            def __init__(self, cfg: LSTMConfig):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=cfg.input_size,
                    hidden_size=cfg.hidden_size,
                    num_layers=cfg.num_layers,
                    dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
                    batch_first=True,
                    bidirectional=cfg.bidirectional,
                )
                out_dim = cfg.hidden_size * (2 if cfg.bidirectional else 1)
                self.head = nn.Sequential(
                    nn.LayerNorm(out_dim),
                    nn.Dropout(cfg.dropout),
                    nn.Linear(out_dim, 1),
                )

            def forward(self, x):
                _, (h, _) = self.lstm(x)
                last = h[-1] if not self.lstm.bidirectional else \
                    __import__("torch").cat([h[-2], h[-1]], dim=-1)
                return self.head(last).squeeze(-1)

        return _Net(self.config)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray,
            X_val: Optional[np.ndarray] = None,
            y_val: Optional[np.ndarray] = None) -> "LSTMModel":
        torch = _require_torch()
        if X_train.ndim != 3:
            raise ValueError(f"X_train must be (N, T, F); got {X_train.shape}")
        self.config.input_size = X_train.shape[-1]
        device = torch.device(self.config.device)
        self._net = self._build_net().to(device)
        opt = torch.optim.Adam(self._net.parameters(),
                               lr=self.config.learning_rate,
                               weight_decay=self.config.weight_decay)
        loss_fn = torch.nn.MSELoss()

        X_t = torch.from_numpy(X_train.astype(np.float32))
        y_t = torch.from_numpy(y_train.astype(np.float32))
        ds = torch.utils.data.TensorDataset(X_t, y_t)
        loader = torch.utils.data.DataLoader(ds, batch_size=self.config.batch_size, shuffle=True)

        best_val = float("inf")
        best_state: Optional[dict] = None
        patience = self.config.patience
        wait = 0
        for epoch in range(self.config.max_epochs):
            self._net.train()
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                pred = self._net(xb)
                loss = loss_fn(pred, yb)
                loss.backward()
                opt.step()
            if X_val is not None and y_val is not None and len(X_val):
                val_mae = float(np.mean(np.abs(self.predict(X_val) - y_val)))
                if val_mae + 1e-9 < best_val:
                    best_val = val_mae
                    best_state = {k: v.detach().cpu().clone() for k, v in self._net.state_dict().items()}
                    wait = 0
                else:
                    wait += 1
                    if wait >= patience:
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
        meta = {"config": asdict(self.config), "feature_columns": self.feature_columns}
        p.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "LSTMModel":
        torch = _require_torch()
        p = Path(path)
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        cfg = LSTMConfig(**meta["config"])
        m = cls(config=cfg, feature_columns=meta["feature_columns"])
        m._net = m._build_net()
        m._net.load_state_dict(torch.load(p, map_location=cfg.device))
        m._net.to(cfg.device)
        m._fitted = True
        return m
