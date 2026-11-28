"""Task 2 DL 모델: LSTM(circEWS) · GRU-D · Transformer. 구조는 실습 neural_models.py(원 논문 이식) 그대로."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .inputs import PredictionData
from .neural_models import CircEWSLSTM, GRUD, TimeSeriesTransformer

SEED = 383


def device() -> torch.device:
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


# ------------------------------------------------------------------ deep learning
DL_SETTINGS = {
    "lstm": {"hidden_dynamic": 128, "hidden_static": 16, "hidden_joint": 64, "dropout": 0.3},
    "grud": {"hidden": 64, "dropout": 0.2, "recurrent_dropout": 0.2},
    "transformer": {"d_model": 64, "heads": 8, "layers": 3, "feedforward": 256, "dropout": 0.1, "position": "learnable", "lr": 1e-3},
}


class SequenceBatcher:
    """grid 행 번호 창 → (values, masks, deltas, lengths). padding은 끝쪽 (실습 모델 규약)."""
    def __init__(self, data: PredictionData):
        self.d = data
        rows = data.seq_rows
        lengths = (rows >= 0).sum(1)
        L = rows.shape[1]
        shift = (L - lengths)[:, None]
        pos = np.arange(L)[None, :] + shift
        aligned = np.where(pos < L, np.take_along_axis(rows, np.minimum(pos, L - 1), axis=1), -1)
        self.rows, self.lengths = aligned, lengths
        self.F, self.S = data.seq_values.shape[1], data.static_values.shape[1]

    def batch(self, idx: np.ndarray, dev):
        r = self.rows[idx]
        valid = r >= 0
        rr = np.where(valid, r, 0)
        v = self.d.seq_values[rr] * valid[..., None]
        m = self.d.seq_mask[rr] & valid[..., None]
        dl = self.d.seq_delta[rr] * valid[..., None]
        s = np.repeat(self.d.static_values[idx][:, None, :], r.shape[1], axis=1) * valid[..., None]
        values = np.concatenate([v, s], -1)
        masks = np.concatenate([m.astype(np.float32), valid[..., None].repeat(self.S, -1).astype(np.float32)], -1)
        deltas = np.concatenate([dl, np.zeros_like(s)], -1)
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(dev)
        return t(values), t(masks), t(deltas), torch.from_numpy(self.lengths[idx].astype(np.int64)).to(dev)


def make_model(kind: str, F: int, S: int, steps: int):
    s = DL_SETTINGS[kind]
    if kind == "lstm":
        return CircEWSLSTM(F + S, F, s, observation_features=True)
    if kind == "grud":
        return GRUD(F + S, s)
    if kind == "transformer":
        return TimeSeriesTransformer(F + S, steps, s, observation_features=True)
    raise ValueError(kind)


class NeuralModel:
    def __init__(self, kind: str, batch_size=512, lr=3e-4, weight_decay=1e-4, max_epochs=8, patience=2):
        self.kind, self.batch_size, self.lr, self.max_epochs, self.patience = kind, batch_size, lr, max_epochs, patience
        self.weight_decay = weight_decay

    def _predict_idx(self, batcher, idx, dev):
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                v, m, d, l = batcher.batch(idx[i:i + 4096], dev)
                out.append(torch.sigmoid(self.model(v, m, d, l)).float().cpu().numpy())
        return np.concatenate(out)

    def fit(self, data: PredictionData, tr: np.ndarray, va: np.ndarray, log=print):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        dev = device()
        self.batcher = SequenceBatcher(data)
        self.model = make_model(self.kind, self.batcher.F, self.batcher.S, data.seq_rows.shape[1]).to(dev)
        lr = DL_SETTINGS[self.kind].get("lr", self.lr)   # 모델별로 두 설정 중 val AUPRC가 높았던 쪽 (decisions.md)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=self.weight_decay)
        y = torch.from_numpy(data.meta.label.to_numpy(np.float32))
        yv = data.meta.label.to_numpy()[va]
        best, best_state, bad = -1, None, 0
        self.history = []
        for epoch in range(self.max_epochs):
            t0 = time.time()
            self.model.train()
            order = rng.permutation(tr)
            losses = []
            for i in range(0, len(order), self.batch_size):
                b = order[i:i + self.batch_size]
                v, m, d, l = self.batcher.batch(b, dev)
                logit = self.model(v, m, d, l)
                loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, y[b].to(dev))
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            pv = self._predict_idx(self.batcher, va, dev)
            ap, auc = average_precision_score(yv, pv), roc_auc_score(yv, pv)
            self.history.append({"epoch": epoch + 1, "train_loss": float(np.mean(losses)), "val_auprc": ap, "val_auroc": auc,
                                 "seconds": time.time() - t0})
            log(f"  {self.kind} epoch {epoch + 1}: loss {np.mean(losses):.4f} val AUPRC {ap:.4f} AUROC {auc:.4f} ({time.time() - t0:.0f}s)")
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.model.load_state_dict(best_state)
        self.dev = dev
        return self

    def predict_idx(self, idx):
        return self._predict_idx(self.batcher, idx, self.dev)

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "state": self.model.state_dict(), "settings": DL_SETTINGS[self.kind]}, path)
