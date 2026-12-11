"""Task 1 EVENTS 생성: 원본 5개 테이블 + ConceptMap → EVENTS long table (스펙 §5 S2, §6 C2).

- 입력: io.load_tables() 결과, itemid 필터로 읽은 observation, ConceptMap
- 출력: EVENT_COLUMNS 스키마의 DataFrame (기록 1개 = 행 1개). 다음 단계 refining.refine_events()로 간다.
- 이 모듈과 io.py만 과제 데이터의 원본 모양을 안다. 아래 단계는 EVENTS 스키마만 본다.
- 데이터에서 fit하는 값은 계산하지 않는다 (분할 전 단계).
- 테이블별 처리: observation 숫자 파싱·GCS 텍스트 점수화, input rate 계산·운반 수액 표시,
  output 소변·irrigant 구분, procedure 시간 정밀도 표시. stay_id가 빈 기록은 시각으로 stay에 붙인다.
"""
from __future__ import annotations

from typing import Collection

import numpy as np
import pandas as pd

from .concept_mapping import ConceptMap

EVENT_COLUMNS = ["subject_id", "hadm_id", "stay_id", "source_table", "itemid", "concept", "feature",
                 "record_kind", "event_time", "end_time", "time_precision", "value", "value_text", "unit",
                 "rate", "rate_unit", "is_instant", "unknown_time", "is_invasive"]


def _empty_like_events(frame: pd.DataFrame) -> pd.DataFrame:
    """없는 EVENT_COLUMNS 열을 NA로 채우고 열 순서를 맞춘다."""
    for column in EVENT_COLUMNS:
        if column not in frame:
            frame[column] = pd.NA
    return frame[EVENT_COLUMNS]


def parse_numeric(text: pd.Series) -> pd.Series:
    """'<0.5', '>1000' 같은 censored 값은 경계값을 유지하고, 나머지 파싱 실패는 NaN."""
    stripped = text.astype("string").str.replace(r"^\s*[<>]=?\s*", "", regex=True).str.replace(",", "", regex=False)
    return pd.to_numeric(stripped, errors="coerce").astype(float)


def assign_stays(frame: pd.DataFrame, static: pd.DataFrame, time_column: str) -> pd.DataFrame:
    """stay_id가 비었지만 hadm_id가 있는 기록을, 시각이 [intime, outtime] 안에 드는 stay에 붙인다."""
    frame = frame.copy()
    frame["stay_id"] = frame["stay_id"].astype("Int64")
    missing = frame.stay_id.isna() & frame.hadm_id.notna() & frame[time_column].notna()
    if missing.any():
        part = frame.loc[missing, ["hadm_id", time_column]].reset_index()
        stays = static[["hadm_id", "stay_id", "intime", "outtime"]].rename(columns={"stay_id": "_stay"})
        merged = part.merge(stays, on="hadm_id", how="inner")
        merged = merged[(merged[time_column] >= merged.intime) & (merged[time_column] <= merged.outtime)]
        merged = merged.drop_duplicates("index")
        frame.loc[merged["index"].to_numpy(), "stay_id"] = merged["_stay"].to_numpy()
    return frame


def observation_events(observation: pd.DataFrame, cmap: ConceptMap) -> pd.DataFrame:
    """observation 측정값 → EVENTS. 숫자 concept은 파싱, GCS(ordinal_text)는 component별 점수로 바꾼다."""
    pieces = []
    obs = observation.rename(columns={"charttime": "event_time"})
    for name, spec in cmap.by_table("observation").items():
        if spec["kind"] == "ordinal_text":
            for component, cspec in spec["components"].items():
                part = obs[obs.itemid == cspec["itemid"]].copy()
                part["value_text"] = part.value.astype("string")
                part["value"] = part.value_text.map(cspec["map"]).astype(float)
                nt = part.value_text.isin(cspec.get("not_testable", []))
                part.loc[nt, "value_text"] = "NOT_TESTABLE"
                part["concept"], part["feature"] = name, component
                pieces.append(part)
            continue
        part = obs[obs.itemid.isin(spec["itemids"])].copy()
        part["value_text"] = part.value.astype("string")
        if name == "capillary_refill":
            part["value"] = part.value_text.map({"Normal <3 Seconds": 0, "Abnormal >3 Seconds": 1})
        else:
            part["value"] = parse_numeric(part.value_text)
        part["concept"], part["feature"] = name, name
        part["is_invasive"] = part.itemid.isin(spec.get("invasive", [])) if "invasive" in spec else pd.NA
        pieces.append(part)
    out = pd.concat(pieces, ignore_index=True)
    out["source_table"], out["record_kind"], out["time_precision"] = "observation", "measurement", "timestamp"
    out["end_time"] = out.event_time
    return _empty_like_events(out)


def carrier_mask(inp: pd.DataFrame, fluid_itemids: Collection[int]) -> pd.Series:
    """수액 기록 중 약물 희석액·운반 수액: 같은 stay(또는 입원)에서 수액이 아닌 input 기록과 시작·끝 시각이 정확히 같은 행.
    실측: crystalloid 투여 행의 88%(부피 60%)가 이 경우이고 중앙값 50 mL (소생 수액 아닌 행은 253 mL)."""
    adm = inp[inp.record_type.eq("administration").fillna(False)]
    key = ["hadm_id", "starttime", "endtime"]
    drug = adm.loc[~adm.itemid.isin(fluid_itemids), key].drop_duplicates()
    drug["_drug"] = True
    fl = inp[key].reset_index().merge(drug, on=key, how="left").set_index("index")["_drug"]
    return fl.reindex(inp.index).fillna(False).astype(bool) & inp.itemid.isin(fluid_itemids)


def input_events(inp: pd.DataFrame, cmap: ConceptMap, static: pd.DataFrame) -> pd.DataFrame:
    """input 투여 기록 → EVENTS. 승압제 rate(mcg/min, units/min)와 수액 rate(mL/h)를 계산하고 운반 수액을 표시한다."""
    item_concept = cmap.item_to_concept("input")
    fluid_ids = set(cmap.concept_itemids("crystalloid")) | set(cmap.concept_itemids("colloid"))
    carrier = carrier_mask(inp, fluid_ids)
    part = inp[inp.itemid.isin(item_concept)].copy()
    part["_carrier"] = carrier.reindex(part.index).to_numpy()
    part = assign_stays(part, static, "starttime")
    part["concept"] = part.itemid.map(item_concept)
    feature = part.concept.copy()
    for name, spec in cmap.by_table("input").items():
        for member, mspec in spec.get("members", {}).items():
            feature[part.itemid.isin(mspec["itemids"])] = member
    feature = feature.where(~part["_carrier"], feature + "_carrier")   # crystalloid_carrier, colloid_carrier
    part["feature"] = feature
    part = part.rename(columns={"starttime": "event_time", "endtime": "end_time"})
    part["value"] = part.amount.astype(float)
    part["record_kind"] = np.where(part.record_type.eq("order").fillna(False).to_numpy(bool), "order", "administration")
    part["time_precision"] = np.where(part.unknown_time.eq("both").fillna(False).to_numpy(bool), "unknown", "timestamp")
    # rate: 체중 없이 계산 (§2.5). instant·종료 불확실·order·0분 구간은 rate 없음
    minutes = (part.end_time - part.event_time).dt.total_seconds() / 60
    rate_ok = (pd.Series(part.record_kind == "administration", index=part.index) & ~part.is_instant.fillna(False).astype(bool)
               & part.unknown_time.isna() & (minutes > 0).fillna(False))
    kinds = part.concept.map({k: v["kind"] for k, v in cmap.by_table("input").items()})
    unit = part.unit.astype("string").str.lower().fillna("")
    rate = pd.Series(np.nan, index=part.index)
    rate_unit = pd.Series(pd.NA, index=part.index, dtype="string")
    drug = rate_ok & kinds.eq("drug_rate")
    mg = drug & unit.eq("mg")
    units = drug & unit.eq("units")
    rate[mg] = part.value[mg] * 1000 / minutes[mg]
    rate_unit[mg] = "mcg/min"
    rate[units] = part.value[units] / minutes[units]
    rate_unit[units] = "units/min"
    fluid = rate_ok & kinds.eq("fluid_volume") & unit.eq("ml")
    rate[fluid] = part.value[fluid] / (minutes[fluid] / 60)
    rate_unit[fluid] = "mL/h"
    part["rate"], part["rate_unit"] = rate, rate_unit
    part["source_table"] = "input"
    return _empty_like_events(part)


def output_events(out: pd.DataFrame, cmap: ConceptMap) -> pd.DataFrame:
    """output 소변 기록 → EVENTS. irrigant 포함 배출량과 irrigant 주입량은 feature로 구분한다 (grid에서 차감)."""
    spec = cmap.concepts["urine"]
    ids = cmap.concept_itemids("urine")
    part = out[out.itemid.isin(ids)].copy().rename(columns={"charttime": "event_time"})
    part["concept"] = "urine"
    part["feature"] = np.select([part.itemid.eq(spec["irrigant"]["out_itemid"]).to_numpy(), part.itemid.eq(spec["irrigant"]["in_itemid"]).to_numpy()],
                                ["urine_plus_irrigant", "irrigant_in"], "urine")
    part["value"] = part.value.astype(float)
    part["end_time"] = part.event_time
    part["source_table"], part["record_kind"], part["time_precision"] = "output", "output", "timestamp"
    return _empty_like_events(part)


def procedure_events(proc: pd.DataFrame, cmap: ConceptMap, static: pd.DataFrame) -> pd.DataFrame:
    """procedure 기록 → EVENTS. 날짜만 있는 기록과 시각 미상 기록은 time_precision으로 표시한다."""
    item_concept = cmap.item_to_concept("procedure")
    part = proc[proc.itemid.isin(item_concept)].copy()
    part = assign_stays(part, static, "starttime")
    part = part.rename(columns={"starttime": "event_time", "endtime": "end_time"})
    part["concept"] = part.itemid.map(item_concept)
    part["feature"] = part.concept
    part["value_text"] = part.value.astype("string")
    part["value"] = pd.to_numeric(part.value, errors="coerce").astype(float)
    part["time_precision"] = np.select([part.is_date.fillna(False).to_numpy(bool), part.unknown_time.eq("both").fillna(False).to_numpy(bool)], ["date", "unknown"], "timestamp")
    part["source_table"], part["record_kind"] = "procedure", "procedure"
    return _empty_like_events(part)


def build_events(tables: dict[str, pd.DataFrame], observation: pd.DataFrame, cmap: ConceptMap) -> pd.DataFrame:
    """4개 소스의 EVENTS를 합치고 열 dtype을 고정한다 (id는 Int64/int64, 시간은 datetime64[us], 문자열은 category)."""
    static = tables["static"]
    pieces = [observation_events(observation, cmap),
              input_events(tables["input"], cmap, static),
              output_events(tables["output"], cmap),
              procedure_events(tables["procedure"], cmap, static)]
    events = pd.concat(pieces, ignore_index=True)
    events["stay_id"] = events.stay_id.astype("Int64")
    events["hadm_id"] = events.hadm_id.astype("Int64")
    events["subject_id"] = events.subject_id.astype("int64")
    events["itemid"] = events.itemid.astype("int64")
    for c in ["event_time", "end_time"]:
        events[c] = events[c].astype("datetime64[us]")
    for c in ["source_table", "concept", "feature", "record_kind", "time_precision", "unit", "rate_unit", "unknown_time"]:
        events[c] = events[c].astype("category")
    events["value"] = pd.to_numeric(events.value, errors="coerce").astype(float)
    events["rate"] = pd.to_numeric(events.rate, errors="coerce").astype(float)
    events["is_instant"] = events.is_instant.astype(object).where(events.is_instant.notna(), None).astype("boolean")
    events["is_invasive"] = events.is_invasive.astype(object).where(events.is_invasive.notna(), None).astype("boolean")
    events["value_text"] = events.value_text.astype("string")
    return events
