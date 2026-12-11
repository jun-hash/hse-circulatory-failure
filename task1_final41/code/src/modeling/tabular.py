"""Task 2 tabular 모델: LR(기준선) · LightGBM. (torch와 같은 프로세스에서 import 금지, src/__init__.py 참고)

- 입력: PredictionData.X_tab (12시간 창 요약 feature, NaN 포함)과 label
- 학습 train, C 선택·조기 종료 validation, 지표 test (L2). 임계값·보정은 tasks/task2_prediction.py에서 한다.
- 호출: tasks/task2_prediction.fit_tabular() (별도 프로세스)
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

SEED = 383


# ------------------------------------------------------------------ logistic regression
class LogisticModel:
    """train median 대입 + 결측 지표(측정 횟수 feature가 이미 있음) + 표준화 + L2 LR. C는 val AUPRC로 선택."""
    def fit(self, X: pd.DataFrame, y: np.ndarray, Xv: pd.DataFrame, yv: np.ndarray,
            Cs: tuple[float, ...] = (0.001, 0.01, 0.1, 1.0)) -> "LogisticModel":
        """train으로 대입값·표준화·LR을 fit하고, C마다 validation AUPRC를 self.search에 남긴다."""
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

    def _transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((X[self.columns].fillna(self.median) - self.mu) / self.sd).clip(-10, 10).to_numpy()

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """양성 확률."""
        return self.model.predict_proba(self._transform(X))[:, 1]

    def coefficients(self) -> pd.DataFrame:
        """표준화 계수 (|coef| 내림차순)."""
        return pd.DataFrame({"feature": self.columns, "coef": self.model.coef_[0]}).assign(abs=lambda d: d.coef.abs()).sort_values("abs", ascending=False)


# ------------------------------------------------------------------ LightGBM
class LightGBMModel:
    """LightGBM 이진 분류. validation average precision으로 조기 종료(100 round)."""
    params = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_child_samples=100, feature_fraction=0.7,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=SEED, num_threads=8,
                  metric="average_precision")

    def fit(self, X: pd.DataFrame, y: np.ndarray, Xv: pd.DataFrame, yv: np.ndarray) -> "LightGBMModel":
        dtr = lgb.Dataset(X, y)
        dva = lgb.Dataset(Xv, yv, reference=dtr)
        self.model = lgb.train(self.params, dtr, num_boost_round=3000, valid_sets=[dva],
                               callbacks=[lgb.early_stopping(100, verbose=False)])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """양성 확률 (best iteration까지)."""
        return self.model.predict(X, num_iteration=self.model.best_iteration)

    def shap(self, X: pd.DataFrame) -> np.ndarray:
        """TreeSHAP 기여도 [N, feature + 1] (마지막 열 = bias)."""
        return self.model.predict(X, num_iteration=self.model.best_iteration, pred_contrib=True)


