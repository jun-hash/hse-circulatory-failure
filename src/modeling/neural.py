"""Task 2 DL 모델: LSTM(circEWS) · GRU-D · Transformer. 구조는 실습 neural_models.py(원 논문 이식) 그대로.

- 입력: PredictionData의 12시간 시퀀스(값 + mask + 경과시간) + static
- 학습 루프만 새로 썼다: AdamW, BCE, gradient clip 1.0, validation AUPRC 조기 종료. seed 383, MPS 우선.
- 호출: tasks/task2_prediction.fit_neural() (별도 프로세스, lightgbm import 금지)
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .inputs import PredictionData
from .neural_models import CircEWSLSTM, GRUD, TimeSeriesTransformer

SEED = 383


def device() -> torch.device:
    """Apple MPS가 있으면 MPS, 없으면 CPU."""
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

    def batch(self, idx: np.ndarray, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """예측 시점 idx의 (values, masks, deltas, lengths) 텐서. static은 매 step에 붙인다."""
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


def make_model(kind: str, F: int, S: int, steps: int) -> torch.nn.Module:
    """kind = lstm | grud | transformer. F = 동적 변수 수, S = static 변수 수, steps = 시퀀스 길이."""
    s = DL_SETTINGS[kind]
    if kind == "lstm":
        return CircEWSLSTM(F + S, F, s, observation_features=True)
    if kind == "grud":
        return GRUD(F + S, s)
    if kind == "transformer":
        return TimeSeriesTransformer(F + S, steps, s, observation_features=True)
    raise ValueError(kind)


class NeuralModel:
    """DL 모델 하나의 학습·예측·저장. 모델별 lr은 DL_SETTINGS에 있으면 그 값을 쓴다."""

    def __init__(self, kind: str, batch_size: int = 512, lr: float = 3e-4, weight_decay: float = 1e-4,
                 max_epochs: int = 8, patience: int = 2):
        self.kind, self.batch_size, self.lr, self.max_epochs, self.patience = kind, batch_size, lr, max_epochs, patience
        self.weight_decay = weight_decay

    def _predict_idx(self, batcher: SequenceBatcher, idx: np.ndarray, dev: torch.device) -> np.ndarray:
        self.model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(idx), 4096):
                v, m, d, l = batcher.batch(idx[i:i + 4096], dev)
                out.append(torch.sigmoid(self.model(v, m, d, l)).float().cpu().numpy())
        return np.concatenate(out)

    def fit(self, data: PredictionData, tr: np.ndarray, va: np.ndarray, log: Callable[[str], None] = print) -> "NeuralModel":
        """tr로 학습, epoch마다 va AUPRC를 보고 가장 좋았던 가중치로 되돌린다 (patience epoch 개선 없으면 멈춤)."""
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

    def predict_idx(self, idx: np.ndarray) -> np.ndarray:
        """예측 시점 idx의 양성 확률."""
        return self._predict_idx(self.batcher, idx, self.dev)

    def save(self, path: Path) -> None:
        """가중치와 설정을 .pt로 저장."""
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": self.kind, "state": self.model.state_dict(), "settings": DL_SETTINGS[self.kind]}, path)
