"""Task 2 예측 입력 (스펙 §5 S7). GRID + LABELS + Splits → tabular 요약 + DL 시퀀스.

- 입력: grid, labels (행 정렬이 같아야 함), static, splits(subject_id, split)
- 출력: PredictionData (예측 가능 시점마다 meta·tabular feature, grid 전체의 표준화 시퀀스 배열)

- 입력은 시점 t와 그 이전 12시간 [t-11h, t]의 grid 값만 쓴다 (L3).
- label track(lbl_*), dx_*, 사망, outtime 파생 열은 입력에 들어갈 수 없다 (L4, assert).
- 결측 대입값·scaler는 train 행으로만 fit한다 (L2). 실습 코드처럼 사전학습 scaler를 읽지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..preprocessing.labels import TARGET, LeakageError

MEASURED = ["heart_rate", "sbp", "dbp", "map", "cvp", "resp_rate", "spo2", "temperature", "fio2",
            "gcs_eye", "gcs_verbal", "gcs_motor", "lactate", "creatinine", "bun", "platelets", "bilirubin",
            "wbc", "hemoglobin", "potassium", "bicarbonate", "glucose", "ph", "pao2"]
DERIVED = ["pf_ratio", "shock_index"]
TREATMENT = ["ne_eq", "vasoactive_minutes", "dobutamine_rate", "milrinone_rate", "vaso_bolus", "fluid_ml", "carrier_ml",
             "rbc_transfusion_ml", "urine_ml", "antibiotic_active", "invasive_ventilation",
             "noninvasive_ventilation", "rrt", "blood_culture_recent", "gcs_verbal_not_testable"]
DYNAMIC = MEASURED + DERIVED + TREATMENT
COMORBID = ["myocardial_infarction", "congestive_heart_failure", "cerebrovascular_disease", "chronic_pulmonary_disease",
            "mild_liver_disease", "diabetes_without_complication", "diabetes_with_complication", "renal_disease",
            "severe_liver_disease"]
FORBIDDEN_PREFIXES = ("lbl_", "dx_", "death", "outtime", "cf_state", "first_onset", "label", "future_unknown")
LOOKBACK = 12


def static_frame(static: pd.DataFrame) -> pd.DataFrame:
    """stay별 static feature: 나이, 성별, 키(120–230cm 밖은 결측), 응급 입원, ICU 종류, 동반질환."""
    st = static.set_index("stay_id")
    out = pd.DataFrame(index=st.index)
    out["age"] = st.age.astype(float)
    out["male"] = st.gender.eq("male").astype(float)
    out["height"] = st.height.where(st.height.between(120, 230)).astype(float)
    out["emergency"] = st.admission_type.eq("emergency").astype(float)
    for t in ["cardio", "medical", "surg_trauma", "med_surg", "neuro"]:
        out[f"icu_{t}"] = st.icu_type.eq(t).astype(float)
    for c in COMORBID:
        out[c] = st[c].astype(float)
    return out


def _windowed_sums(arr: np.ndarray, row_first: np.ndarray, window: int) -> np.ndarray:
    """각 행 r에 대해 [max(r-window+1, stay 첫 행), r] 합 (stay 경계를 넘지 않음)."""
    cs = np.vstack([np.zeros((1, arr.shape[1])), np.cumsum(arr, axis=0)])
    r = np.arange(len(arr))
    start = np.maximum(r - window + 1, row_first)
    return cs[r + 1] - cs[start]


def tabular_features(grid: pd.DataFrame, rows: np.ndarray, row_first: np.ndarray) -> pd.DataFrame:
    """rows(grid 행 번호)마다 lookback 창 요약: last, mean, min, max, slope, 측정 횟수."""
    X = grid[DYNAMIC].to_numpy(float)
    m = ~np.isnan(X)
    Xz = np.where(m, X, 0.0)
    t = grid.hours_in_stay.to_numpy(float)[:, None] * np.ones((1, X.shape[1]))
    n = _windowed_sums(m.astype(float), row_first, LOOKBACK)
    sy = _windowed_sums(Xz, row_first, LOOKBACK)
    st = _windowed_sums(np.where(m, t, 0), row_first, LOOKBACK)
    sty = _windowed_sums(np.where(m, t * Xz, 0), row_first, LOOKBACK)
    stt = _windowed_sums(np.where(m, t * t, 0), row_first, LOOKBACK)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = sy / n
        den = n * stt - st ** 2
        slope = np.where((n >= 2) & (den > 1e-9), (n * sty - st * sy) / den, np.nan)
    mean[n == 0] = np.nan
    # rolling min/max: stay 경계 안에서 pandas groupby rolling
    g = grid[DYNAMIC].groupby(grid.stay_id.to_numpy(), sort=False)
    mn = g.rolling(LOOKBACK, min_periods=1).min().to_numpy()
    mx = g.rolling(LOOKBACK, min_periods=1).max().to_numpy()
    feats = {}
    for j, f in enumerate(DYNAMIC):
        feats[f"{f}__last"] = X[rows, j]
        feats[f"{f}__mean"] = mean[rows, j]
        feats[f"{f}__min"] = mn[rows, j]
        feats[f"{f}__max"] = mx[rows, j]
        feats[f"{f}__slope"] = slope[rows, j]
    obs_cols = [f"{f}_observed" for f in MEASURED]
    cnt = _windowed_sums(grid[obs_cols].to_numpy(float), row_first, LOOKBACK)
    for j, f in enumerate(MEASURED):
        feats[f"{f}__n_obs"] = cnt[rows, j]
    feats["hours_in_stay"] = grid.hours_in_stay.to_numpy()[rows]
    feats["weight_kg"] = grid.weight_kg.to_numpy()[rows]
    feats["weight_imputed"] = grid.weight_imputed.to_numpy(float)[rows]
    return pd.DataFrame(feats)


@dataclass
class PredictionData:
    """Task 2 모델이 공유하는 입력. N = 예측 가능 시점 수, F = 동적 변수 수, S = static 변수 수."""
    meta: pd.DataFrame                 # subject_id, stay_id, timestamp, split, label, grid_row
    X_tab: pd.DataFrame                # tabular features (원값, NaN 포함)
    seq_rows: np.ndarray               # [N, LOOKBACK] grid 행 번호 (-1 = padding)
    seq_values: np.ndarray             # [grid_rows, F] 표준화 값 (train 통계), NaN → 0
    seq_mask: np.ndarray               # [grid_rows, F] 실제 관측 여부
    seq_delta: np.ndarray              # [grid_rows, F] 마지막 관측 후 시간
    static_values: np.ndarray          # [N, S] 표준화 static
    dynamic_names: list = field(default_factory=list)
    static_names: list = field(default_factory=list)

    def idx(self, split: str) -> np.ndarray:
        """split에 속한 예측 시점의 위치 (meta 행 번호)."""
        return np.flatnonzero(self.meta.split.to_numpy() == split)


def assert_no_leakage(columns: list[str] | pd.Index) -> None:
    """FORBIDDEN_PREFIXES(라벨 track, 진단, 사망, outtime 등)로 시작하는 열이 있으면 LeakageError."""
    bad = [c for c in columns if c.startswith(FORBIDDEN_PREFIXES)]
    if bad:
        raise LeakageError(f"forbidden columns in model input: {bad}")


def prepare_prediction_inputs(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame,
                              splits: pd.DataFrame) -> PredictionData:
    """eligible 시점만 골라 tabular feature와 DL 시퀀스를 만든다. 표준화 통계는 train 행으로만 구한다."""
    grid = grid.reset_index(drop=True)
    if not (grid[["stay_id", "timestamp"]].to_numpy() == labels[["stay_id", "timestamp"]].to_numpy()).all():
        raise ValueError("grid and labels must be row-aligned")
    stay_first = grid.groupby("stay_id", sort=False).cumcount().to_numpy()
    row_first = np.arange(len(grid)) - stay_first
    use = labels[f"{TARGET}_eligible"].to_numpy(bool)
    rows = np.flatnonzero(use)
    meta = labels.loc[use, ["subject_id", "stay_id", "timestamp", "hours_in_stay", "first_onset", "future_unknown_hours"]].reset_index(drop=True)
    meta["label"] = labels.loc[use, f"{TARGET}_label"].astype(int).to_numpy()
    meta["grid_row"] = rows
    meta = meta.merge(splits, on="subject_id", how="left")
    if meta.split.isna().any():
        raise ValueError("rows without split")
    X_tab = tabular_features(grid, rows, row_first)
    sf = static_frame(static).reindex(meta.stay_id).reset_index(drop=True)
    X_tab = pd.concat([X_tab, sf], axis=1)
    assert_no_leakage(X_tab.columns)
    # ---- DL 시퀀스: grid 전체를 train 통계로 표준화
    train_rows = np.flatnonzero(np.isin(grid.subject_id.to_numpy(), splits.loc[splits.split == "train", "subject_id"]))
    V = grid[DYNAMIC].to_numpy(float)
    mask = np.zeros_like(V, dtype=bool)
    for j, f in enumerate(DYNAMIC):
        mask[:, j] = grid[f"{f}_observed"].to_numpy(bool) if f"{f}_observed" in grid else ~np.isnan(V[:, j])
    delta = np.zeros_like(V)
    for j, f in enumerate(DYNAMIC):
        delta[:, j] = grid[f"{f}_elapsed"].to_numpy(float) if f"{f}_elapsed" in grid else 0.0
    delta = np.nan_to_num(np.clip(delta, 0, 48), nan=48.0)
    mu = np.nanmean(V[train_rows], axis=0)
    sd = np.nanstd(V[train_rows], axis=0)
    sd[sd < 1e-6] = 1.0
    Z = np.nan_to_num((V - mu) / sd, nan=0.0).astype(np.float32)
    offsets = np.arange(-LOOKBACK + 1, 1)
    seq_rows = rows[:, None] + offsets[None, :]
    seq_rows = np.where(seq_rows >= row_first[rows][:, None], seq_rows, -1)
    s_mu = sf.loc[meta.split.eq("train").to_numpy()].mean()
    s_sd = sf.loc[meta.split.eq("train").to_numpy()].std().replace(0, 1)
    S = ((sf - s_mu) / s_sd).fillna(0.0).to_numpy(np.float32)
    return PredictionData(meta=meta, X_tab=X_tab, seq_rows=seq_rows, seq_values=Z, seq_mask=mask,
                          seq_delta=delta.astype(np.float32), static_values=S,
                          dynamic_names=DYNAMIC, static_names=list(sf.columns))
