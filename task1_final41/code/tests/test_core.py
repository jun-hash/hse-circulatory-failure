"""핵심 규칙의 합성 데이터 테스트: 분할, 라벨(첫 onset·eligible·follow-up), 누수 assert, ffill 상한."""
import numpy as np
import pandas as pd
import pytest

from src.preprocessing.splits import make_splits, SplitMismatchError
from src.preprocessing import labels as L
from src.preprocessing.timeline import _ffill_limited
from src.modeling.inputs import assert_no_leakage

CFG = {"horizon_hours": 8, "min_hours_in_stay": 1}


def _states(cf, stay=1, hours=None, outtime_h=None):
    n = len(cf)
    t0 = pd.Timestamp("2150-01-01")
    ts = t0 + pd.to_timedelta(np.arange(1, n + 1), unit="h")
    st = pd.DataFrame({"subject_id": stay, "hadm_id": stay, "stay_id": stay, "timestamp": ts, "hours_in_stay": np.arange(1, n + 1),
                       "cf_state": pd.array(cf, dtype="Int8")})
    static = pd.DataFrame({"stay_id": [stay], "outtime": [t0 + pd.Timedelta(hours=outtime_h or n)]})
    return st, static


def test_splits_disjoint_and_reused(tmp_path):
    static = pd.DataFrame({"subject_id": np.arange(100)})
    s1 = make_splits(static, 383, (0.7, 0.15, 0.15), tmp_path / "s.csv")
    assert not (s1.train & s1.test) and len(s1.train | s1.validation | s1.test) == 100
    s2 = make_splits(static, 383, (0.7, 0.15, 0.15), tmp_path / "s.csv")
    assert s1 == s2
    with pytest.raises(SplitMismatchError):
        make_splits(static.iloc[:50], 383, (0.7, 0.15, 0.15), tmp_path / "s.csv")


def test_first_onset_positive_window_and_exclusion():
    cf = [0] * 20 + [1, 1, 0, 0, 1] + [0] * 5
    st, static = _states(cf)
    lab = L.build_labels(st, static, CFG)
    onset_h = 21
    elig = lab[lab.circulatory_failure_eligible]
    assert (elig.hours_in_stay < onset_h).all()                       # 첫 onset 이후(회복 후 포함) 예측 없음
    pos = elig[elig.circulatory_failure_label == 1].hours_in_stay
    assert pos.min() == onset_h - 8 and pos.max() == onset_h - 1       # (t, t+8h] 규칙
    assert (elig[elig.hours_in_stay < onset_h - 8].circulatory_failure_label == 0).all()


def test_incomplete_followup_is_not_negative():
    st, static = _states([0] * 10, outtime_h=10)
    lab = L.build_labels(st, static, CFG)
    late = lab[lab.hours_in_stay > 2]
    assert late.circulatory_failure_label.isna().all() and not late.circulatory_failure_eligible.any()


def test_unknown_state_not_eligible():
    st, static = _states([0, None, 0] + [0] * 20)
    lab = L.build_labels(st, static, CFG)
    assert not lab.loc[lab.hours_in_stay == 2, "circulatory_failure_eligible"].iloc[0]


def test_ffill_is_past_only_and_capped():
    v = np.array([np.nan, 5.0, np.nan, np.nan, np.nan, 7.0])
    filled, elapsed = _ffill_limited(v, ~np.isnan(v), np.arange(1, 7, dtype=float), np.zeros(6, int), limit=2)
    assert np.isnan(filled[0])                                         # 미래 값으로 채우지 않음
    assert filled[2] == 5 and filled[3] == 5 and np.isnan(filled[4])  # 2시간 상한


def test_leakage_assert():
    assert_no_leakage(["lactate__last", "age"])
    for bad in ["lbl_lactate", "dx_cardiac_arrest", "death_adm", "first_onset"]:
        with pytest.raises(L.LeakageError):
            assert_no_leakage(["age", bad])
