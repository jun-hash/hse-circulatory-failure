"""Task 2 평가: 지표 + 환자 단위 bootstrap 95% CI, 이벤트 단위 alarm 평가, calibration, subgroup.

- 입력: 라벨 y, 예측 확률 p, 환자 id(groups), validation에서 정한 임계값
- 출력: dict/DataFrame (tasks/task2_prediction.run()이 output/prediction/*.csv로 저장)

- 시점끼리 상관이 있으므로 bootstrap은 행이 아니라 환자(subject)를 복원추출한다 (cluster bootstrap).
- 임계값은 validation에서 F1 최대로 정하고 test에 그대로 적용한다 (실습 select_threshold와 동일 규칙).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

SEED = 383


def select_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """F1이 최대가 되는 임계값 (validation에서 정해 test에 그대로 적용)."""
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def _metrics(y: np.ndarray, p: np.ndarray, thr: float, w: np.ndarray | None = None) -> dict:
    """AUROC, AUPRC, recall, precision. w = 행 가중치 (bootstrap 복원추출 횟수)."""
    pred = p >= thr
    w = np.ones_like(p) if w is None else w
    tp = np.sum(w * (pred & (y == 1)))
    fp = np.sum(w * (pred & (y == 0)))
    fn = np.sum(w * (~pred & (y == 1)))
    return {"auroc": roc_auc_score(y, p, sample_weight=w), "auprc": average_precision_score(y, p, sample_weight=w),
            "recall": tp / max(tp + fn, 1e-12), "precision": tp / max(tp + fp, 1e-12)}


def bootstrap_metrics(y: np.ndarray, p: np.ndarray, groups: np.ndarray, thr: float, n_boot: int = 1000,
                      seed: int = SEED) -> dict:
    """환자 단위 cluster bootstrap. 반환: 점추정 + {지표}_lo/_hi (2.5/97.5 백분위)."""
    rng = np.random.default_rng(seed)
    point = _metrics(y, p, thr)
    uniq, inv = np.unique(groups, return_inverse=True)
    samples = {k: [] for k in point}
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[inv].astype(float)
        if w[y == 1].sum() == 0 or w[y == 0].sum() == 0:
            continue
        for k, v in _metrics(y, p, thr, w).items():
            samples[k].append(v)
    out = {}
    for k, v in point.items():
        out[k] = v
        out[f"{k}_lo"], out[f"{k}_hi"] = np.percentile(samples[k], [2.5, 97.5])
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """quantile bin ECE (양성이 드물어 등간격 bin은 대부분 비어 있음)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ece = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece)


TAIL_QUANTILES = [0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 1.0]


def reliability_curve(y: np.ndarray, p: np.ndarray, quantiles: list[float] = TAIL_QUANTILES) -> pd.DataFrame:
    """양성이 드물어 상위 위험 구간을 촘촘히 나눈 quantile bin (그림용)."""
    edges = np.unique(np.quantile(p, quantiles))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return pd.DataFrame({"bin": idx, "p": p, "y": y}).groupby("bin").agg(mean_pred=("p", "mean"), observed=("y", "mean"), n=("y", "size")).reset_index()


class Calibrator:
    """validation 예측으로 fit하는 재보정기. method = "isotonic" 또는 "platt"."""

    def __init__(self, method: str):
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> "Calibrator":
        if self.method == "isotonic":
            self.m = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)
        else:  # Platt: logit(p) 위 1차 로지스틱
            self.m = LogisticRegression().fit(_logit(p)[:, None], y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        return self.m.predict(p) if self.method == "isotonic" else self.m.predict_proba(_logit(p)[:, None])[:, 1]


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def alarm_counts(meta: pd.DataFrame, p: np.ndarray, thr: float, horizon_h: int = 8, silence_h: int = 4) -> pd.DataFrame:
    """Hyland 2020 방식 이벤트 단위 평가의 stay별 집계 (bootstrap 용).
    - 경보: 확률 ≥ thr, 경보 후 silence_h 동안 재경보 억제 (alarm fatigue 완화).
    - event: onset 직전 8h 안에 예측 가능 시점이 있던 onset. captured: 그 창에 경보 ≥ 1.
    - true alarm: 이후 8h 안에 onset이 온 경보.
    """
    df = meta[["subject_id", "stay_id", "timestamp", "first_onset"]].assign(p=p).sort_values(["stay_id", "timestamp"])
    rows = []
    H = np.timedelta64(horizon_h, "h")
    for stay, g in df.groupby("stay_id", sort=False):
        ts = g.timestamp.to_numpy()
        fired, last = [], None
        for t, pr in zip(ts, g.p.to_numpy()):
            if pr >= thr and (last is None or (t - last) >= np.timedelta64(silence_h, "h")):
                fired.append(t); last = t
        onset = g.first_onset.iloc[0]
        ev = cap = cap2 = cap4 = tru = 0; lead = np.nan
        if pd.notna(onset):
            on = np.datetime64(onset)
            hit = [a for a in fired if on - H <= a < on]
            tru = len(hit)
            if ((ts >= on - H) & (ts < on)).any():
                ev = 1
                if hit:
                    cap = 1; lead = (on - hit[0]) / np.timedelta64(1, "h")
                    cap2 = int(lead >= 2); cap4 = int(lead >= 4)   # 첫 경보가 onset 2h·4h 이상 전
        rows.append((g.subject_id.iloc[0], stay, ev, cap, cap2, cap4, len(fired), tru, len(g), lead))
    return pd.DataFrame(rows, columns=["subject_id", "stay_id", "events", "captured", "captured_2h", "captured_4h", "alarms", "true_alarms", "hours", "lead_h"])


def _alarm_summary(c: pd.DataFrame) -> dict:
    """stay별 집계 → event recall(리드타임 2h·4h 포함), alarm precision, 환자·일당 경보 수, 리드타임 중앙값."""
    return {"events": int(c.events.sum()), "event_recall": c.captured.sum() / max(c.events.sum(), 1),
            "event_recall_lead_2h": c.captured_2h.sum() / max(c.events.sum(), 1), "event_recall_lead_4h": c.captured_4h.sum() / max(c.events.sum(), 1),
            "alarms": int(c.alarms.sum()),
            "alarm_precision": c.true_alarms.sum() / max(c.alarms.sum(), 1), "alarms_per_patient_day": c.alarms.sum() / max(c.hours.sum(), 1) * 24,
            "median_lead_time_h": float(c.lead_h.median())}


def alarm_evaluation(meta: pd.DataFrame, p: np.ndarray, thr: float, horizon_h: int = 8, silence_h: int = 4,
                     n_boot: int = 1000, seed: int = SEED) -> dict:
    """이벤트 단위 지표 + 환자 단위 bootstrap 95% CI."""
    c = alarm_counts(meta, p, thr, horizon_h, silence_h)
    out = _alarm_summary(c)
    if n_boot:
        rng = np.random.default_rng(seed)
        by = c.groupby("subject_id")[["events", "captured", "alarms", "true_alarms", "hours", "captured_2h", "captured_4h"]].sum()
        arr = by.to_numpy(float)
        samples = []
        for _ in range(n_boot):
            s_ = arr[rng.integers(0, len(arr), len(arr))].sum(0)
            samples.append((s_[1] / max(s_[0], 1), s_[3] / max(s_[2], 1), s_[2] / max(s_[4], 1) * 24, s_[5] / max(s_[0], 1), s_[6] / max(s_[0], 1)))
        samples = np.array(samples)
        for j, k in enumerate(["event_recall", "alarm_precision", "alarms_per_patient_day", "event_recall_lead_2h", "event_recall_lead_4h"]):
            out[f"{k}_lo"], out[f"{k}_hi"] = np.percentile(samples[:, j], [2.5, 97.5])
    return out


def calibration_ci(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n_boot: int = 1000, bins: int = 10,
                   seed: int = SEED) -> dict:
    """Brier·ECE의 환자 단위 bootstrap CI. ECE bin 경계는 점추정의 quantile로 고정."""
    rng = np.random.default_rng(seed)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    uniq, inv = np.unique(groups, return_inverse=True)
    def stats(w):
        brier = np.sum(w * (p - y) ** 2) / w.sum()
        ece = 0.0
        for b in range(len(edges) - 1):
            m = idx == b; wb = w[m].sum()
            if wb > 0:
                ece += wb / w.sum() * abs(np.sum(w[m] * p[m]) / wb - np.sum(w[m] * y[m]) / wb)
        return brier, ece
    pb, pe = stats(np.ones_like(p))
    vals = np.array([stats(np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)) for _ in range(n_boot)])
    return {"brier": pb, "brier_lo": np.percentile(vals[:, 0], 2.5), "brier_hi": np.percentile(vals[:, 0], 97.5),
            "ece": pe, "ece_lo": np.percentile(vals[:, 1], 2.5), "ece_hi": np.percentile(vals[:, 1], 97.5)}


def subgroup_table(meta: pd.DataFrame, static: pd.DataFrame, p: np.ndarray, thr: float, model: str,
                   n_boot: int = 300) -> pd.DataFrame:
    """성별·나이 구간·ICU 종류·입원 유형·인종별 지표와 CI. 양성이나 음성이 10개 미만인 군은 note만 남긴다."""
    st = static.set_index("stay_id")
    m = meta.assign(p=p)
    m["gender"] = st.gender.reindex(m.stay_id).to_numpy()
    age = st.age.reindex(m.stay_id).to_numpy()
    m["age_group"] = pd.cut(age, [0, 50, 65, 80, 200], right=False, labels=["<50", "50–64", "65–79", "≥80"]).astype(str)
    m["icu_type"] = st.icu_type.reindex(m.stay_id).to_numpy()
    m["admission_type"] = st.admission_type.reindex(m.stay_id).to_numpy()
    race = st.race.reindex(m.stay_id)
    m["race"] = race.where(race.isin(["white", "black", "hispanic", "asian"]), "other/unknown").to_numpy()
    rows = []
    for col in ["gender", "age_group", "icu_type", "admission_type", "race"]:
        for val, g in m.groupby(col):
            y = g.label.to_numpy()
            if y.sum() < 10 or (y == 0).sum() < 10:
                rows.append({"model": model, "attribute": col, "group": val, "n": len(g), "positives": int(y.sum()), "note": "too few positives"})
                continue
            r = bootstrap_metrics(y, g.p.to_numpy(), g.subject_id.to_numpy(), thr, n_boot=n_boot)
            rows.append({"model": model, "attribute": col, "group": val, "n": len(g), "positives": int(y.sum()), **r})
    return pd.DataFrame(rows)
