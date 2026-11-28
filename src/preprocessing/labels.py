"""Task 1 라벨: circulatory failure 상태 판정과 예측 라벨 (스펙 §2.2–2.3, §5 S6, §6 C6).

Hyland et al. 2020 (Nat Med) Methods를 1시간 grid로 옮겼다.
- 입력: grid, 정제된 EVENTS(라벨용 lactate 보간), config/labeling.yaml, static(outtime)
- 출력: states(lbl_* track + cf_state), labels(first_onset, eligible, label, label_reason)
  → output/cache/{states,labels}.parquet, output/eda/label_summary.csv
- 정의: lactate ≥ 2 mmol/L 이면서 (MAP ≤ 65 mmHg 또는 승압제·강심제 ≥ 30분/시간).
- label track(lbl_*)은 라벨에만 쓴다. lactate 보간은 미래 측정을 쓰므로 feature로 넘기지 않는다 (L4).
- 상태 3가지: 1 = CF, 0 = 정상, NA = 판단 불가(데이터 없음 또는 부분 충족).
- 첫 onset만 쓴다. onset 이후 시점은 예측 대상이 아니다 (L5).
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

TARGET = "circulatory_failure"


class LeakageError(RuntimeError):
    """예측 시점이 onset 이후이거나, 금지된 열이 모델 입력에 들어갔을 때."""


def interpolate_lactate_for_labels(grid: pd.DataFrame, events: pd.DataFrame, cfg: Mapping) -> np.ndarray:
    """Hyland 2020 lactate 보간 (라벨 전용).
    - 측정 사이 두 값이 임계값(2) 같은 쪽: 선형 보간
    - 임계값을 넘나듦: 간격 < 6h면 선형 보간, 아니면 앞뒤로 최대 3h씩 fill, 나머지 결측
    - stay 시작 전·끝 후: 정상값이면 무한 fill, 비정상이면 3h
    """
    thr, gap, lim = cfg["lactate_threshold"], cfg["interp_max_gap_hours"], cfg["abnormal_fill_hours"]
    lab = events[(events.concept == "lactate") & events.value.notna() & events.stay_id.notna()]
    lab = lab.assign(stay_id=lab.stay_id.astype("int64"))
    stay_rows = grid.groupby("stay_id", sort=False).indices
    intime = (grid.timestamp - pd.to_timedelta(grid.hours_in_stay, unit="h")).groupby(grid.stay_id).first()
    out = np.full(len(grid), np.nan)
    hours_all = grid.hours_in_stay.to_numpy()
    for stay, g in lab.groupby("stay_id"):
        if stay not in stay_rows:
            continue
        t = ((g.event_time - intime[stay]).dt.total_seconds() / 3600).to_numpy()
        v = g.value.to_numpy()
        order = np.argsort(t)
        t, v = t[order], v[order]
        # 같은 시각 여러 값 → 최댓값 (보수적)
        ut, inv = np.unique(t, return_inverse=True)
        uv = np.full(len(ut), -np.inf)
        np.maximum.at(uv, inv, v)
        t, v = ut, uv
        rows = stay_rows[stay]
        h = hours_all[rows]
        res = np.full(len(h), np.nan)
        hi = v >= thr
        # 측정 사이
        for i in range(len(t) - 1):
            a, b = t[i], t[i + 1]
            m = (h >= a) & (h <= b)
            if not m.any():
                continue
            if hi[i] == hi[i + 1] or (b - a) < gap:
                res[m] = np.interp(h[m], [a, b], [v[i], v[i + 1]])
            else:
                res[m & (h <= a + lim)] = v[i]
                res[m & (h >= b - lim)] = v[i + 1]
        # 첫 측정 이전, 마지막 측정 이후
        before, after = h < t[0], h > t[-1]
        res[before & ((not hi[0]) | (h >= t[0] - lim))] = v[0]
        res[after & ((not hi[-1]) | (h <= t[-1] + lim))] = v[-1]
        out[rows] = res
    return out


def annotate_states(grid: pd.DataFrame, events: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """칸마다 CF 상태(cf_state: 1 = CF, 0 = 정상, NA = 판단 불가)와 라벨 전용 track(lbl_lactate, lbl_map, lbl_vaso).

    cfg는 labeling.yaml 전체. states = 2면 기준 미충족을 정상으로(주 분석), 3이면 Hyland 원문(부분 충족 = NA).
    """
    c = cfg["circulatory_failure"]
    states = grid[["subject_id", "hadm_id", "stay_id", "bin", "timestamp", "hours_in_stay"]].copy()
    states["lbl_lactate"] = interpolate_lactate_for_labels(grid, events, c)
    # MAP: 그 칸의 실측 median(침습 우선). 없으면 직전 map_carry_hours 칸의 실측까지만 이어 씀
    # (MIMIC MAP 측정 간격 p90 = 1h, output/eda/measurement_intervals.csv)
    states["lbl_map"] = grid.groupby("stay_id")["map_raw"].ffill(limit=c["map_carry_hours"]).to_numpy()
    states["lbl_vaso"] = (grid["vasoactive_minutes"].to_numpy() >= c["vasoactive_min_minutes"]).astype(float)
    states.loc[grid["vasoactive_minutes"].isna().to_numpy(), "lbl_vaso"] = np.nan
    lac, mp, vs = states.lbl_lactate.to_numpy(), states.lbl_map.to_numpy(), states.lbl_vaso.to_numpy()
    lac_hi = lac >= c["lactate_threshold"]
    lac_lo = lac < c["lactate_threshold"]
    map_lo = mp <= c["map_max"]
    map_hi = mp > c["map_max"]
    vaso_on = vs == 1
    vaso_off = vs == 0
    cf = np.full(len(states), np.nan)
    cf[lac_hi & (map_lo | vaso_on)] = 1
    if c["states"] == 3:
        cf[lac_lo & map_hi & vaso_off] = 0              # 부분 충족·결측은 NA (Hyland)
    else:
        cf[~np.isnan(lac) & ~(lac_hi & (map_lo | vaso_on)) & (~np.isnan(mp) | vaso_on)] = 0
    states["cf_state"] = pd.array(np.where(np.isnan(cf), pd.NA, cf), dtype="Int8")
    return states


def build_labels(states: pd.DataFrame, static: pd.DataFrame, cfg: Mapping) -> pd.DataFrame:
    """첫 onset 기준 예측 라벨.

    - eligible: 현재 상태 정상(0), 첫 onset 이전, 입실 후 min_hours_in_stay 이상
    - label 1: 첫 onset이 (t, t + horizon]에 있음. label 0: 아니고 t + horizon까지 ICU에 있음. 나머지 NA
    - label_reason: 각 칸이 왜 그 상태인지 (positive, negative, after_onset, unknown_state, ...)
    - eligible 시점이 onset 이후면 LeakageError
    """
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    lab = states[["subject_id", "hadm_id", "stay_id", "timestamp", "hours_in_stay", "cf_state"]].copy()
    onset = lab[lab.cf_state == 1].groupby("stay_id").timestamp.min().rename("first_onset")
    lab = lab.merge(onset, on="stay_id", how="left")
    lab = lab.merge(static[["stay_id", "outtime"]], on="stay_id", how="left")
    first_known = lab[lab.cf_state.notna()].groupby("stay_id").cf_state.first()
    prevalent = first_known[first_known == 1].index
    cf = lab.cf_state
    before_onset = lab.first_onset.isna() | (lab.timestamp < lab.first_onset)
    eligible = cf.eq(0).fillna(False).astype(bool) & before_onset & (lab.hours_in_stay >= cfg["min_hours_in_stay"])
    positive = lab.first_onset.notna() & (lab.first_onset > lab.timestamp) & (lab.first_onset <= lab.timestamp + horizon)
    complete = (lab.timestamp + horizon) <= lab.outtime
    label = pd.Series(pd.NA, index=lab.index, dtype="Int8")
    label[eligible & positive] = 1
    label[eligible & ~positive & complete] = 0
    # 미래 8h 안 unknown 상태 시간 수 (실습식 보수 규칙 민감도 분석용)
    unknown = cf.isna().astype(float).to_numpy()
    cs = np.r_[0, np.cumsum(unknown)]
    idx = np.arange(len(lab))
    stay_end = lab.groupby("stay_id").cumcount(ascending=False).to_numpy()
    upto = np.minimum(idx + cfg["horizon_hours"], idx + stay_end)
    lab["future_unknown_hours"] = cs[upto + 1] - cs[idx + 1]
    reason = np.select(
        [lab.stay_id.isin(prevalent) & ~eligible & lab.timestamp.le(lab.first_onset.fillna(pd.Timestamp.max)),
         ~before_onset, cf.isna(), eligible & positive, eligible & ~positive & complete, eligible],
        ["prevalent_at_admission", "after_onset", "unknown_state", "positive", "negative", "incomplete_followup"],
        "other")
    lab["label_reason"] = pd.Categorical(reason)
    lab[f"{TARGET}_eligible"] = eligible & label.notna()
    lab[f"{TARGET}_label"] = label
    if (lab.loc[lab[f"{TARGET}_eligible"], "timestamp"] >= lab.loc[lab[f"{TARGET}_eligible"], "first_onset"]).any():
        raise LeakageError("eligible prediction time at or after onset")
    return lab.drop(columns=["outtime"])


def label_summary(labels: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """split별(all, train, validation, test) 예측 시점 수, 양성 비율, onset이 있는 stay 비율."""
    lab = labels.merge(splits, on="subject_id")
    rows = []
    for name, g in [("all", lab)] + list(lab.groupby("split")):
        e = g[g[f"{TARGET}_eligible"]]
        stays = g.groupby("stay_id").agg(onset=("first_onset", lambda s: s.notna().any()),
                                         has_eligible=(f"{TARGET}_eligible", "any"))
        rows.append({"split": name, "grid_rows": len(g), "eligible_rows": len(e),
                     "positive_rows": int(e[f"{TARGET}_label"].eq(1).sum()),
                     "positive_fraction_rows": float(e[f"{TARGET}_label"].mean()) if len(e) else np.nan,
                     "stays": len(stays), "stays_with_onset": int(stays.onset.sum()),
                     "stay_onset_fraction": float(stays.onset.mean()),
                     "stays_with_eligible": int(stays.has_eligible.sum()),
                     "unknown_state_rows": int(g.cf_state.isna().sum())})
    return pd.DataFrame(rows)
