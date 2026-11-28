"""Task 2 tabular 모델: LR(기준선) · LightGBM. (torch와 같은 프로세스에서 import 금지, src/__init__.py 참고)

- 학습 train, 조기 종료·임계값·보정 validation, 지표 test (L2).
- DL 구조는 실습 코드(neural_models.py, 원 논문 구현 이식)를 그대로 쓰고, 학습 루프만 새로 썼다.
"""
from __future__ import annotations

import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .inputs import PredictionData

SEED = 383


# ------------------------------------------------------------------ logistic regression
class LogisticModel:
    """train median 대입 + 결측 지표(측정 횟수 feature가 이미 있음) + 표준화 + L2 LR. C는 val AUPRC로 선택."""
    def fit(self, X: pd.DataFrame, y: np.ndarray, Xv: pd.DataFrame, yv: np.ndarray, Cs=(0.001, 0.01, 0.1, 1.0)):
        self.columns = list(X.columns)
        self.median = X.median()
        Z = X.fillna(self.median)
        self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        Zt = ((Z - self.mu) / self.sd).clip(-10, 10).to_numpy()
        Zv = self._transform(Xv)
        best = None
        self.search = []
        for C in Cs:
            m = LogisticRegression(C=C, max_iter=2000, solver="lbfgs")
            m.fit(Zt, y)
            ap = average_precision_score(yv, m.predict_proba(Zv)[:, 1])
            self.search.append({"C": C, "val_auprc": ap})
            if best is None or ap > best[0]:
                best = (ap, C, m)
        self.C, self.model = best[1], best[2]
        return self

    def _transform(self, X):
        return ((X[self.columns].fillna(self.median) - self.mu) / self.sd).clip(-10, 10).to_numpy()

    def predict(self, X):
        return self.model.predict_proba(self._transform(X))[:, 1]

    def coefficients(self) -> pd.DataFrame:
        return pd.DataFrame({"feature": self.columns, "coef": self.model.coef_[0]}).assign(abs=lambda d: d.coef.abs()).sort_values("abs", ascending=False)


# ------------------------------------------------------------------ LightGBM
class LightGBMModel:
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=100, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=8,
                  metric="average_precision")

    def fit(self, X, y, Xv, yv):
        dtr = lgb.Dataset(X, y)
        dva = lgb.Dataset(Xv, yv, reference=dtr)
        self.model = lgb.train(self.params, dtr, num_boost_round=3000, valid_sets=[dva],
                               callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict(self, X):
        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def shap(self, X):
        return self.model.predict(X, num_iteration=self.model.best_iteration, pred_contrib=True)


