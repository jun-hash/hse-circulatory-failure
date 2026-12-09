"""Task 3 핵심 규칙 단위 테스트 (작은 합성 데이터). code 폴더에서 python -m pytest -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.tasks.task3_phenotyping import Prep, apply_k_rule, best_jaccard, name_phenotypes, summarize, window_rows

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config" / "phenotyping.yaml").read_text(encoding="utf-8"))


def _grid(n=20):
    t = pd.date_range("2150-01-01 01:00", periods=n, freq="h")
    return pd.DataFrame({"stay_id": 1, "timestamp": t, "map": np.arange(n, dtype=float)})


def test_window_starts_at_onset_bin_and_spans_12_hours():
    g = _grid(); onset = pd.Series({1: g.timestamp[5]})
    w = window_rows(g, onset, 0, 12)
    assert w["map"].tolist() == list(range(5, 17))          # onset 칸 포함 12칸, onset 이전 칸 없음
    assert w.rel_h.min() == 0 and w.rel_h.max() < 12


def test_early_window_has_no_post_onset_bins():
    g = _grid(); onset = pd.Series({1: g.timestamp[5]})
    w = window_rows(g, onset, -3 + 1e-6, 1e-6)
    assert w["map"].tolist() == [3.0, 4.0, 5.0]              # 직전 2칸 + onset 칸


def test_summarize_keeps_missing_as_nan():
    g = pd.DataFrame({"stay_id": [1, 1, 2], "map": [np.nan, np.nan, 70.0]})
    s = summarize(g, {"map_min": {"column": "map", "how": "min"}})
    assert np.isnan(s.loc[1, "map_min"]) and s.loc[2, "map_min"] == 70.0


def test_prep_statistics_come_from_train_only():
    X = pd.DataFrame({"lactate_max": [1, 2, 3, 4, np.nan, 100.0], "age": [50, 60, 70, 80, 90, 20.0]}, index=list("abcdef"))
    train = pd.Index(list("abcd"))
    p = Prep(["lactate_max"], clip=4).fit(X, train)
    assert np.isclose(p.med["lactate_max"], np.median(np.log1p([1, 2, 3, 4])))   # 시험 행(100)이 대입값에 섞이지 않음
    assert np.isclose(p.mu["age"], 65.0)
    Z = p.transform(X)
    assert Z.loc["e", "lactate_max"] == (p.med["lactate_max"] - p.mu["lactate_max"]) / p.sd["lactate_max"]   # 결측 → train 중앙값
    assert Z.abs().to_numpy().max() <= 4


def test_k_rule_picks_highest_silhouette_among_eligible():
    sel = pd.DataFrame({"k": [2, 3, 4, 5, 6], "silhouette_train": [0.20, 0.11, 0.12, 0.13, 0.15],
                        "min_cluster_share": [0.4, 0.2, 0.1, 0.03, 0.08], "boot_ari_median": [0.9, 0.9, 0.8, 0.85, 0.6]})
    k, why, ok = apply_k_rule(sel, CFG["clustering"]["rule"])
    assert (k, why) == (4, "rule")                            # 2: min_k 미만, 5: 작은 군집, 6: 불안정
    assert ok.tolist() == [False, True, True, False, False]


def test_k_rule_fallback_when_nothing_passes():
    sel = pd.DataFrame({"k": [2, 3, 4], "silhouette_train": [0.3, 0.1, 0.2], "min_cluster_share": [0.01] * 3, "boot_ari_median": [0.9] * 3})
    k, why, _ = apply_k_rule(sel, CFG["clustering"]["rule"])
    assert k == 4 and why.startswith("fallback")


def test_best_jaccard_is_label_invariant_and_detects_splits():
    main = pd.Series(["A", "A", "B", "B"], index=[1, 2, 3, 4])
    assert best_jaccard(main, pd.Series([7, 7, 9, 9], index=[1, 2, 3, 4])) == {"A": 1.0, "B": 1.0}
    assert best_jaccard(main, pd.Series([7, 8, 9, 9], index=[1, 2, 3, 4]))["A"] == 0.5


def test_naming_uses_first_matching_rule_and_numbers_duplicates():
    cols = ["lactate_max", "ph_min", "creatinine_max", "bun_max", "bilirubin_max", "platelets_min", "hemoglobin_min", "age"]
    c = pd.DataFrame([[1.5, -1.5, 0, 0, 0, 0, 0, 0], [1.2, -0.9, 0, 0, 0, 0, 0, 0], [-0.3, 0.3, -0.6, -0.6, 0, 0, 0, 0]], columns=cols, index=["P1", "P2", "P3"])
    assert name_phenotypes(c, CFG["naming"]) == {"P1": "Severe metabolic shock", "P2": "Severe metabolic shock 2", "P3": "Mild, preserved organ function"}


def test_inputs_exclude_treatment_and_outcome_columns():
    used = {f["column"] for f in CFG["features"].values()} | set(CFG["static_features"])
    assert not used & {"ne_eq", "fluid_ml", "invasive_ventilation", "rrt", "antibiotic_active", "death_adm", "dobutamine_rate", "milrinone_rate"}
