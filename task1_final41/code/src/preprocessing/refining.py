"""Task 1 EVENTS 정제 (스펙 §5 S3). 값은 지우되 단계별 행·값 수를 waterfall로 남긴다.

- 입력: events.build_events() 결과, config/refining.yaml, ConceptMap(bounds, 단위), static (입원·ICU 시각)
- 출력: (정제된 EVENTS, waterfall 표) → output/cache/events_refined.parquet, output/eda/refining_waterfall.csv
- 규칙 값은 config/refining.yaml 과 concept_map.yaml에만 있다. 이상한 측정값은 행을 지우지 않고 값만 결측으로 둔다.
- 단계: 1 ICU 밖 기록 → 2 시각 미상·order → 3 시간 오류 → 4 값 파싱 → 5 단위 변환 → 6 생리 범위 outlier
  → 7 input 음수·rate 상한 → 8 중복·혈압 불일치 → 9 값이 남지 않은 행 제거
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .concept_mapping import ConceptMap


class Waterfall:
    """정제 단계별로 concept마다 영향받은 행 수를 기록한다 (effect = rows_dropped / values_set_missing)."""

    def __init__(self, events: pd.DataFrame):
        self.rows = []
        self._log("0_extracted", "rows", events, None)

    def _log(self, step: str, kind: str, frame: pd.DataFrame, mask: pd.Series | None) -> None:
        counts = (frame.concept.value_counts() if mask is None else frame.loc[mask, "concept"].value_counts())
        for concept, n in counts.items():
            self.rows.append({"step": step, "effect": kind, "concept": concept, "n": int(n)})

    def drop(self, step: str, frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
        """mask 행을 지우고 기록한다."""
        self._log(step, "rows_dropped", frame, mask)
        return frame.loc[~mask]

    def null(self, step: str, frame: pd.DataFrame, mask: pd.Series) -> pd.DataFrame:
        """mask 행의 value를 결측으로 바꾸고 기록한다 (행은 남긴다)."""
        self._log(step, "values_set_missing", frame, mask)
        frame.loc[mask, "value"] = np.nan
        return frame

    def table(self, final: pd.DataFrame) -> pd.DataFrame:
        """최종 행 수를 더해 waterfall 표를 만든다 (n = 0인 줄은 뺀다)."""
        self._log("9_final", "rows", final, None)
        out = pd.DataFrame(self.rows)
        return out[out.n > 0].reset_index(drop=True)


def refine_events(events: pd.DataFrame, refining_cfg: dict, cmap: ConceptMap,
                  static: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """모듈 docstring의 1–9단계를 순서대로 적용한다. 반환: (정제된 EVENTS, waterfall 표)."""
    ev = events.copy()
    ev["raw_value"] = ev.value
    wf = Waterfall(ev)
    concepts = cmap.concepts

    # 1. ICU stay 밖 기록 (stay_id 없음): 외래·병동 기록 → grid에 쓰지 않음
    ev = wf.drop("1_no_icu_stay", ev, ev.stay_id.isna())

    # 2. 시각 미상·order (input order 819,205행 = unknown_time both)
    unknown = ev.time_precision.astype(str).ne("timestamp") | ev.event_time.isna()
    if refining_cfg["input"]["drop_orders"]:
        unknown |= ev.record_kind.astype(str).eq("order")
    ev = wf.drop("2_unknown_time_or_order", ev, unknown)

    # 3. 시간 오류: 역전 구간, 입원 기간 밖, (점 기록) ICU 재원 밖
    ev = wf.drop("3a_reversed_interval", ev, ev.end_time.notna() & (ev.end_time < ev.event_time))
    adm = static[["stay_id", "admittime", "dischtime", "intime", "outtime"]].copy()
    adm["stay_id"] = adm.stay_id.astype("Int64")
    ev = ev.merge(adm, on="stay_id", how="left")
    outside_adm = (ev.event_time < ev.admittime) | (ev.event_time > ev.dischtime)
    ev = wf.drop("3b_outside_admission", ev, outside_adm)
    end = ev.end_time.fillna(ev.event_time)
    is_point = ev.record_kind.astype(str).isin(["measurement", "output"])
    outside_stay = np.where(is_point, (ev.event_time < ev.intime) | (ev.event_time > ev.outtime),
                            (end < ev.intime) | (ev.event_time > ev.outtime))
    ev = wf.drop("3c_outside_icu_stay_window", ev, pd.Series(outside_stay, index=ev.index))
    ev = ev.drop(columns=["admittime", "dischtime", "intime", "outtime"])

    # 4. 값 파싱: 비식별화 토큰('___'), 숫자 아님
    meas = ev.record_kind.astype(str).eq("measurement")
    redacted = meas & ev.value_text.isin(list(cmap.redacted_tokens)).fillna(False).astype(bool)
    ev = wf.null("4a_redacted_value", ev, redacted)
    unparsed = meas & ev.value.isna() & ~redacted & ev.value_text.ne("NOT_TESTABLE").fillna(True).astype(bool)
    ev = wf.null("4b_unparseable_value", ev, unparsed)

    # 5. 단위 변환
    for name, spec in concepts.items():
        sel = ev.concept.eq(name)
        if name == "albumin":
            factors = ev.loc[sel, "unit"].astype("string").fillna("g/dL").map({"g/dL": 1.0, "g/L": 0.1, "mg/dL": 0.001})
            ev.loc[sel, "value"] = ev.loc[sel, "value"] * factors
        if "fahrenheit" in spec:
            f = sel & ev.itemid.isin(spec["fahrenheit"])
            ev.loc[f, "value"] = (ev.loc[f, "value"] - 32) * 5 / 9
        if "lbs" in spec:
            lb = sel & ev.itemid.isin(spec["lbs"])
            ev.loc[lb, "value"] = ev.loc[lb, "value"] * 0.45359237
        if spec.get("percent_to_fraction"):
            pct = sel & (ev.value > 1)
            ev.loc[pct, "value"] = ev.loc[pct, "value"] / 100

    # 6. outlier: concept별 생리적 범위 밖 → set_missing
    for name, spec in concepts.items():
        if "bounds" not in spec or spec["table"] not in ("observation", "output"):
            continue
        lo, hi = spec["bounds"]
        sel = ev.concept.eq(name) & ev.value.notna() & ((ev.value < lo) | (ev.value > hi))
        if spec["table"] == "output":
            sel &= ev.feature.eq("urine")
        ev = wf.null(f"6_outlier_{name}", ev, sel)

    # 7. input: 음수 amount, rate 상한, bolus 상한
    adm_rows = ev.record_kind.astype(str).eq("administration")
    ev = wf.drop("7a_negative_amount", ev, adm_rows & (ev.value < 0))
    caps = refining_cfg["input"]["max_rate"]
    too_fast = pd.Series(False, index=ev.index)
    for member, cap in caps.items():
        too_fast |= ev.feature.eq(member) & (ev.rate > cap["value"])
    for name, spec in concepts.items():
        if spec.get("kind") == "fluid_volume":
            sel = ev.concept.eq(name)
            too_fast |= sel & (ev.rate > spec["max_rate_ml_per_h"])
            too_fast |= sel & ev.is_instant.fillna(False).astype(bool) & (ev.value > refining_cfg["input"]["max_bolus_ml"])
    ev = wf.drop("7b_input_rate_outlier", ev, too_fast)

    # 8. 중복: 완전히 같은 기록은 하나만
    key = ["stay_id", "itemid", "event_time", "end_time", "value", "value_text"]
    dup = ev.duplicated(subset=key, keep="first")
    ev = wf.drop("8a_exact_duplicate", ev, dup)

    # 8b. 임상 불일치: 같은 stay·같은 시각 SBP < DBP → 셋 다 결측, MAP ∉ [DBP, SBP] → MAP 결측
    bp = ev[ev.concept.isin(["sbp", "dbp", "map"]) & ev.value.notna()]
    wide = bp.pivot_table(index=["stay_id", "event_time", "is_invasive"], columns="concept", values="value", aggfunc="median", observed=True)
    for c in ["sbp", "dbp", "map"]:
        if c not in wide:
            wide[c] = np.nan
    bad_all = wide.index[(wide.sbp < wide.dbp)]
    bad_map = wide.index[(wide["map"] < wide.dbp) | (wide["map"] > wide.sbp)]
    idx = pd.MultiIndex.from_frame(ev[["stay_id", "event_time", "is_invasive"]])
    in_bp = ev.concept.isin(["sbp", "dbp", "map"])
    ev = wf.null("8b_sbp_below_dbp", ev, pd.Series(idx.isin(bad_all), index=ev.index) & in_bp & ev.value.notna())
    ev = wf.null("8c_map_outside_dbp_sbp", ev, pd.Series(idx.isin(bad_map), index=ev.index) & ev.concept.eq("map") & ev.value.notna())

    # 9. 값이 남지 않은 측정 행 제거 (NOT_TESTABLE GCS는 플래그로 유지)
    empty = ev.record_kind.astype(str).isin(["measurement", "output"]) & ev.value.isna() & ev.value_text.ne("NOT_TESTABLE").fillna(True).astype(bool)
    ev = wf.drop("9a_no_value_left", ev, empty)
    ev = ev.reset_index(drop=True)
    return ev, wf.table(ev)
