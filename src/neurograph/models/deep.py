"""Sequence models (LSTM and Transformer) trained with chronological early stopping.

Input: the same feature matrix as the classical models. Each prediction uses the
previous ``seq_len`` feature rows ending on the forecast date, so no future row is read.
Training uses only the training block; the most recent ``val_fraction`` of it is held out
for early stopping, never shuffled.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from neurograph.models.base import ForecastModel

TARGET_SCALE = 100.0  # work in percent so gradients are well scaled


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for deep models. Install torch to use them.") from exc
    return torch


def _windows(values: np.ndarray, ends: np.ndarray, seq_len: int) -> np.ndarray:
    offsets = np.arange(-seq_len + 1, 1)
    return values[ends[:, None] + offsets[None, :]]


class SequenceForecaster(ForecastModel):
    def __init__(
        self,
        name: str,
        architecture: str,
        seq_len: int = 20,
        hidden: int = 32,
        layers: int = 1,
        dropout: float = 0.1,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        max_epochs: int = 40,
        patience: int = 6,
        batch_size: int = 64,
        val_fraction: float = 0.15,
        seed: int = 0,
    ) -> None:
        if architecture not in {"lstm", "transformer"}:
            raise ValueError("architecture must be 'lstm' or 'transformer'")
        if seq_len < 2 or not 0 < val_fraction < 0.5:
            raise ValueError("invalid sequence or validation settings")
        self.name = name
        self.architecture = architecture
        self.seq_len = seq_len
        self.hidden = hidden
        self.layers = layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.seed = seed
        self._history: pd.DataFrame | None = None
        self.model_ = None
        self.best_epoch_: int | None = None

    # causal access to earlier feature rows, supplied by the walk-forward runner
    def attach_history(self, X_full: pd.DataFrame) -> None:
        self._history = X_full

    def _build_net(self, n_features: int):
        torch = _torch()
        nn = torch.nn

        class LSTMNet(nn.Module):
            def __init__(s, f, h, layers, dropout):
                super().__init__()
                s.lstm = nn.LSTM(f, h, num_layers=layers, batch_first=True,
                                 dropout=dropout if layers > 1 else 0.0)
                s.head = nn.Linear(h, 1)

            def forward(s, x):
                out, _ = s.lstm(x)
                return s.head(out[:, -1]).squeeze(-1)

        class TransformerNet(nn.Module):
            def __init__(s, f, d, layers, dropout, seq_len):
                super().__init__()
                s.proj = nn.Linear(f, d)
                s.pos = nn.Parameter(torch.zeros(1, seq_len, d))
                enc_layer = nn.TransformerEncoderLayer(
                    d_model=d, nhead=4, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
                s.encoder = nn.TransformerEncoder(enc_layer, num_layers=layers)
                s.head = nn.Linear(d, 1)

            def forward(s, x):
                h = s.encoder(s.proj(x) + s.pos)
                return s.head(h.mean(dim=1)).squeeze(-1)

        if self.architecture == "lstm":
            return LSTMNet(n_features, self.hidden, self.layers, self.dropout)
        return TransformerNet(n_features, self.hidden, self.layers, self.dropout, self.seq_len)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> SequenceForecaster:
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if len(X) < self.seq_len + 30:
            raise ValueError("not enough training rows for the chosen sequence length")

        self.mu_ = X.mean()
        self.sd_ = X.std(ddof=0).replace(0.0, 1.0)
        Xs = ((X - self.mu_) / self.sd_).to_numpy(dtype=np.float32)
        ys = (y.to_numpy(dtype=np.float32) * TARGET_SCALE)

        ends = np.arange(self.seq_len - 1, len(Xs))
        W = _windows(Xs, ends, self.seq_len)
        T = ys[ends]
        n_val = max(int(round(len(T) * self.val_fraction)), 1)
        W_tr, T_tr = W[:-n_val], T[:-n_val]
        W_va, T_va = W[-n_val:], T[-n_val:]

        net = self._build_net(Xs.shape[1])
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.MSELoss()
        g = torch.Generator().manual_seed(self.seed)
        Wt, Tt = torch.tensor(W_tr), torch.tensor(T_tr)
        Wv, Tv = torch.tensor(W_va), torch.tensor(T_va)

        best = (float("inf"), None, None)
        stale = 0
        for epoch in range(self.max_epochs):
            net.train()
            perm = torch.randperm(len(Wt), generator=g)
            for i in range(0, len(Wt), self.batch_size):
                b = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(net(Wt[b]), Tt[b])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                val = float(loss_fn(net(Wv), Tv))
            if val < best[0] - 1e-6:
                best = (val, {k: v.clone() for k, v in net.state_dict().items()}, epoch)
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        net.load_state_dict(best[1])
        self.best_epoch_ = best[2]
        self.model_ = net.eval()
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.model_ is None:
            raise RuntimeError("Model is not fitted")
        torch = _torch()
        source = self._history if self._history is not None else X
        pos = source.index.get_indexer(X.index)
        if (pos < 0).any():
            raise ValueError("prediction rows are missing from the attached history")
        if (pos < self.seq_len - 1).any():
            raise ValueError("not enough history before the first prediction row")
        Xs = ((source - self.mu_) / self.sd_).to_numpy(dtype=np.float32)
        W = _windows(Xs, pos, self.seq_len)
        with torch.no_grad():
            out = self.model_(torch.tensor(W)).numpy()
        return np.asarray(out, dtype=float) / TARGET_SCALE


def default_deep_factories(seed: int) -> dict[str, Callable[[], ForecastModel]]:
    return {
        "lstm": lambda: SequenceForecaster("lstm", "lstm", seed=seed),
        "transformer": lambda: SequenceForecaster("transformer", "transformer", seed=seed),
    }
