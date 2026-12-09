"""Task 1 시계열: 정제된 EVENTS → stay × 1시간 GRID (스펙 §5 S5, §6 C5).

- 입력: refining.refine_events() 결과, static, config/timeline.yaml, ConceptMap, TrainStats(train 체중 median)
- 출력: grid DataFrame (output/cache/grid.parquet). 측정값은 *_raw(칸 실측), *_observed, *_count, *_elapsed와 함께 저장

실습 timeline.py는 stay·기록마다 Python 반복문을 돌아 이 데이터 크기(약 100배)에서 느리다.
같은 규칙을 numpy 벡터 연산으로 다시 구현했다.

규칙
- 시간 칸 k(1부터)는 (intime + (k-1)h, intime + k h]. 마지막 칸 끝 = outtime. timestamp = 칸 끝.
- 측정값은 칸 안에서 concept별 aggregation, 비면 과거 방향으로 ffill_hours까지만 채움 (L3, L6).
- 승압제 NE-eq와 수액은 구간 겹침 비율로 칸에 배분. 체중 결측은 TrainStats의 train 성별 median.
- input·procedure 무기록 칸 = 0 은 그 stay에 해당 테이블 기록이 있을 때만 (스펙 §2.4, Q6).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Collection, Mapping

import numpy as np
import pandas as pd

from .concept_mapping import ConceptMap

HOUR = np.timedelta64(3600, "s")


@dataclass(frozen=True)
class TrainStats:
    """train 환자로만 fit한 값 (L2). weight_median_kg[gender | "__all__"], fitted_on = train subject_id."""
    weight_median_kg: Mapping[str, float]
    fitted_on: frozenset[int]


# ---------------------------------------------------------------- skeleton
def make_skeleton(static: pd.DataFrame) -> pd.DataFrame:
    """stay마다 ceil(재원 시간)개의 1시간 칸. attrs에 stay별 첫 행 번호와 칸 수를 남긴다."""
    st = static[static.outtime > static.intime].sort_values("stay_id").reset_index(drop=True)
    los_h = (st.outtime - st.intime).dt.total_seconds().to_numpy() / 3600
    nbins = np.ceil(los_h).astype(int)
    rep = np.repeat(np.arange(len(st)), nbins)
    first = np.r_[0, np.cumsum(nbins)[:-1]]
    k = np.arange(nbins.sum()) - np.repeat(first, nbins) + 1
    intime = st.intime.to_numpy()[rep]
    outtime = st.outtime.to_numpy()[rep]
    end = np.minimum(intime + k * HOUR, outtime)
    start = intime + (k - 1) * HOUR
    grid = pd.DataFrame({"subject_id": st.subject_id.to_numpy()[rep], "hadm_id": st.hadm_id.to_numpy()[rep],
                         "stay_id": st.stay_id.to_numpy()[rep], "bin": k, "interval_start": start, "timestamp": end,
                         "hours_in_stay": (end - intime) / HOUR, "interval_hours": (end - start) / HOUR})
    grid.attrs["stay_first_row"] = dict(zip(st.stay_id.to_numpy(), first))
    grid.attrs["stay_nbins"] = dict(zip(st.stay_id.to_numpy(), nbins))
    return grid


class _Index:
    """stay_id + 시각 → grid 행 번호."""
    def __init__(self, grid: pd.DataFrame, static: pd.DataFrame):
        st = static.set_index("stay_id")
        ids = np.array(sorted(grid.attrs["stay_first_row"]))
        self.first = pd.Series([grid.attrs["stay_first_row"][s] for s in ids], index=ids)
        self.nbins = pd.Series([grid.attrs["stay_nbins"][s] for s in ids], index=ids)
        self.intime = st.loc[ids, "intime"]
        self.row_stay_first = np.repeat(self.first.to_numpy(), self.nbins.to_numpy())

    def bin_of(self, stay_ids: np.ndarray, times: np.ndarray) -> np.ndarray:
        """시각이 속한 칸 번호(1부터). 재원 밖 시각은 첫·마지막 칸으로 clip."""
        intime = self.intime.reindex(stay_ids).to_numpy()
        hours = (times - intime) / HOUR
        return np.clip(np.ceil(hours), 1, self.nbins.reindex(stay_ids).to_numpy()).astype(int)

    def row_of(self, stay_ids: np.ndarray, times: np.ndarray) -> np.ndarray:
        """(stay, 시각) → grid 행 번호."""
        stay_ids = np.asarray(stay_ids)
        return self.first.reindex(stay_ids).to_numpy() + self.bin_of(stay_ids, np.asarray(times)) - 1

    def overlaps(self, stay_ids: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """구간 [start, end]을 시간 칸으로 펼친다 → (행 번호, 원래 구간 index, 겹친 분)."""
        stay_ids = np.asarray(stay_ids)
        starts = np.asarray(starts, dtype="datetime64[us]")
        ends = np.asarray(ends, dtype="datetime64[us]")
        intime = self.intime.reindex(stay_ids).to_numpy().astype("datetime64[us]")
        nb = self.nbins.reindex(stay_ids).to_numpy()
        b0 = np.clip(np.floor((starts - intime) / HOUR).astype(int) + 1, 1, nb)
        b1 = np.clip(np.ceil((ends - intime) / HOUR).astype(int), 1, nb)
        b1 = np.maximum(b1, b0)
        counts = b1 - b0 + 1
        src = np.repeat(np.arange(len(stay_ids)), counts)
        offs = np.arange(counts.sum()) - np.repeat(np.r_[0, np.cumsum(counts)[:-1]], counts)
        bins = b0[src] + offs
        bin_start = intime[src] + (bins - 1) * HOUR
        bin_end = intime[src] + bins * HOUR
        ov = (np.minimum(ends[src], bin_end) - np.maximum(starts[src], bin_start)) / np.timedelta64(60, "s")
        rows = self.first.reindex(stay_ids).to_numpy()[src] + bins - 1
        return rows, src, np.maximum(ov, 0.0)


def _ffill_limited(values: np.ndarray, observed: np.ndarray, hours: np.ndarray, stay_first: np.ndarray,
                   limit: float) -> tuple[np.ndarray, np.ndarray]:
    """stay 안에서 과거 방향으로만, 마지막 관측 후 limit 시간까지 채운다. 반환: (채운 값, 마지막 관측 후 경과 시간)."""
    n = len(values)
    pos = np.where(observed, np.arange(n), -1)
    last = np.maximum.accumulate(pos)
    valid = last >= stay_first
    elapsed = np.full(n, np.nan)
    elapsed[valid] = hours[valid] - hours[last[valid]]
    filled = np.full(n, np.nan)
    ok = valid & (elapsed <= limit + 1e-9)
    filled[ok] = values[last[ok]]
    return filled, elapsed


def fit_train_stats(events: pd.DataFrame, static: pd.DataFrame, subject_ids: Collection[int], cmap: ConceptMap) -> TrainStats:
    """train 환자(subject_ids)의 관측 체중으로 성별 median을 구한다 (체중 결측 대입용)."""
    weights = stay_weights(events, cmap)
    st = static[static.subject_id.isin(subject_ids)][["stay_id", "gender"]].merge(weights, on="stay_id", how="inner")
    med = st.groupby("gender").weight_kg.median().to_dict()
    med["__all__"] = float(st.weight_kg.median())
    return TrainStats(weight_median_kg=med, fitted_on=frozenset(int(s) for s in subject_ids))


def stay_weights(events: pd.DataFrame, cmap: ConceptMap) -> pd.DataFrame:
    """stay별 관측 체중: priority 순서대로 첫 itemid의 가장 이른 유효값 (스펙 §2.7)."""
    spec = cmap.concepts["weight"]
    w = events[(events.concept == "weight") & events.value.notna()][["stay_id", "itemid", "event_time", "value"]].copy()
    w["prio"] = w.itemid.map({i: p for p, i in enumerate(spec["priority"])})
    w = w.sort_values(["stay_id", "prio", "event_time"]).drop_duplicates("stay_id")
    return w[["stay_id", "value"]].rename(columns={"value": "weight_kg"}).astype({"stay_id": "int64"})


# ---------------------------------------------------------------- main
def build_timelines(events: pd.DataFrame, static: pd.DataFrame, timeline_cfg: Mapping, cmap: ConceptMap,
                    train_stats: TrainStats, documented_stays: Mapping[str, Collection[int]]) -> pd.DataFrame:
    """정제된 EVENTS → stay × 1시간 GRID.

    documented_stays["input" | "procedure"]: 그 테이블 기록이 있는 stay. 이 stay에서만 무기록 칸을 0으로 두고,
    나머지 stay는 NaN으로 둔다 (결측을 "투여 없음"으로 보지 않기 위해).
    열 순서는 아래 helper 호출 순서와 같다 (측정값 → 체중 → 승압제 → 수액 → 항생제 → 처치 → 소변 → 파생).
    """
    if timeline_cfg["grid_hours"] != 1:
        raise ValueError("this implementation builds a 1-hour grid (spec decision)")
    grid = make_skeleton(static)
    ix = _Index(grid, static)
    n = len(grid)
    hours = grid.hours_in_stay.to_numpy()
    cols: dict[str, np.ndarray] = {}
    ev = events[events.stay_id.notna()].copy()
    ev["stay_id"] = ev.stay_id.astype("int64")
    ev = ev[ev.stay_id.isin(ix.first.index)]

    cols.update(_measurement_columns(ev, cmap, ix, n, hours))
    weight_cols = _weight_columns(ev, static, grid, cmap, train_stats)
    cols.update(weight_cols)

    has_input = np.isin(grid.stay_id.to_numpy(), list(documented_stays["input"]))
    has_proc = np.isin(grid.stay_id.to_numpy(), list(documented_stays["procedure"]))
    zero_or_nan_input = np.where(has_input, 0.0, np.nan)
    zero_or_nan_proc = np.where(has_proc, 0.0, np.nan)
    adm = ev[ev.record_kind == "administration"]
    cols.update(_vasoactive_columns(adm, cmap, ix, n, weight_cols["weight_kg"], has_input))
    cols.update(_fluid_columns(adm, ix, n, has_input))
    # 항생제: 투여 후 active_hours 동안 활성
    abx = adm[adm.concept == "antibiotic"]
    cols["antibiotic_active"] = _active_after(ix, n, abx, cmap.concepts["antibiotic"]["active_hours"], zero_or_nan_input)
    cols.update(_procedure_columns(ev[ev.record_kind == "procedure"], cmap, ix, n, has_proc, zero_or_nan_proc))
    cols.update(_urine_columns(ev, ix, n))

    # ---- 파생 임상 변수 (문헌)
    with np.errstate(divide="ignore", invalid="ignore"):
        cols["pf_ratio"] = cols["pao2"] / cols["fio2"]          # SOFA 호흡 (Vincent 1996)
        cols["shock_index"] = cols["heart_rate"] / cols["sbp"]  # Allgöwer shock index
    grid = pd.concat([grid, pd.DataFrame(cols, index=grid.index)], axis=1)
    if grid.duplicated(["stay_id", "timestamp"]).any():
        raise ValueError("duplicate (stay_id, timestamp) in grid")
    return grid


# ---------------------------------------------------------------- column groups
def _measurement_columns(ev: pd.DataFrame, cmap: ConceptMap, ix: _Index, n: int, hours: np.ndarray) -> dict[str, np.ndarray]:
    """observation 측정값: 칸 안 aggregation(침습 우선) → 과거 방향 제한 ffill. GCS는 칸의 마지막 기록.

    concept마다 {name, name_raw, name_observed, name_count, name_elapsed} 열과
    gcs_verbal_not_testable(삽관 등으로 평가 불가), gcs_total을 만든다.
    """
    stay_first = ix.row_stay_first
    cols: dict[str, np.ndarray] = {}
    meas = ev[(ev.record_kind == "measurement") & ev.value.notna()].copy()
    meas["row"] = ix.row_of(meas.stay_id.to_numpy(), meas.event_time.to_numpy())
    feats = {}
    for name, spec in cmap.by_table("observation").items():
        if spec["kind"] != "numeric" or name == "weight":
            continue
        part = meas[meas.concept == name]
        agg = spec["aggregation"]
        if name == "capillary_refill":
            paired = part.groupby(["row", "event_time"], sort=True).value.max()
            grouped = paired.groupby(level="row")
            feats[name] = (grouped.last(), grouped.size(), spec["ffill_hours"])
            continue
        if "invasive" in spec:
            inv = part[part.itemid.isin(spec["invasive"])].groupby("row").value.agg(agg)
            non = part[~part.itemid.isin(spec["invasive"])].groupby("row").value.agg(agg)
            series = inv.combine_first(non)
        else:
            series = part.groupby("row").value.agg(agg)
        feats[name] = (series, part.groupby("row").size(), spec["ffill_hours"])
    gcs = cmap.concepts["gcs"]
    gev = ev[ev.concept == "gcs"].copy()
    gev["row"] = ix.row_of(gev.stay_id.to_numpy(), gev.event_time.to_numpy())
    gev = gev.sort_values(["row", "event_time"])
    for comp in gcs["components"]:
        part = gev[gev.feature == comp]
        last = part.groupby("row").tail(1).set_index("row")
        nt = last.value_text.eq("NOT_TESTABLE").fillna(False)
        if comp == "gcs_verbal":
            ntv = np.zeros(n, bool)
            ntv[last.index[nt.to_numpy()]] = True
            obs_any = np.zeros(n, bool)
            obs_any[last.index] = True
            ntf, _ = _ffill_limited(ntv.astype(float), obs_any, hours, stay_first, gcs["ffill_hours"])
            cols["gcs_verbal_not_testable"] = np.nan_to_num(ntf, nan=0.0)
        series = last.value[~nt.to_numpy()].dropna()
        feats[comp] = (series, part.groupby("row").size(), gcs["ffill_hours"])
    for name, (series, counts, limit) in feats.items():
        raw = np.full(n, np.nan)
        raw[series.index.to_numpy()] = series.to_numpy()
        observed = ~np.isnan(raw)
        filled, elapsed = _ffill_limited(raw, observed, hours, stay_first, limit)
        cnt = np.zeros(n, np.int32)
        cnt[counts.index.to_numpy()] = counts.to_numpy()
        cols[name], cols[f"{name}_raw"] = filled, raw
        cols[f"{name}_observed"], cols[f"{name}_count"], cols[f"{name}_elapsed"] = observed, cnt, elapsed
    cols["gcs_total"] = cols["gcs_eye"] + cols["gcs_motor"] + np.where(cols["gcs_verbal_not_testable"] > 0, np.nan, cols["gcs_verbal"])
    return cols


def _weight_columns(ev: pd.DataFrame, static: pd.DataFrame, grid: pd.DataFrame, cmap: ConceptMap,
                    train_stats: TrainStats) -> dict[str, np.ndarray]:
    """At each bin end, use the first available weight from the best source so far."""
    st = static.set_index("stay_id")
    w = np.full(len(grid), np.nan)
    weights = ev.loc[ev.concept.eq("weight") & ev.value.notna()]
    for item in reversed(cmap.concepts["weight"]["priority"]):
        first = weights.loc[weights.itemid.eq(item)].sort_values("event_time").drop_duplicates("stay_id").set_index("stay_id")
        times = grid.stay_id.map(first.event_time)
        known = grid.timestamp.ge(times)
        w[known] = grid.loc[known, "stay_id"].map(first.value)
    imputed = np.isnan(w)
    gender = st.gender.reindex(grid.stay_id).to_numpy()
    fallback = np.array([train_stats.weight_median_kg.get(g, train_stats.weight_median_kg["__all__"]) for g in gender])
    w[imputed] = fallback[imputed]
    return {"weight_kg": w, "weight_imputed": imputed}


def _vasoactive_columns(adm: pd.DataFrame, cmap: ConceptMap, ix: _Index, n: int, w: np.ndarray,
                        has_input: np.ndarray) -> dict[str, np.ndarray]:
    """승압제·강심제: 약물별 칸 평균 rate(mcg/kg/min, vasopressin은 U/min), NE-eq, 활성 분, bolus 여부."""
    cols: dict[str, np.ndarray] = {}
    vaso_spec, ino_spec = cmap.concepts["vasopressor"], cmap.concepts["inotrope"]
    members = {**{m: ("vasopressor", s) for m, s in vaso_spec["members"].items()},
               **{m: ("inotrope", s) for m, s in ino_spec["members"].items()}}
    drugs = adm[adm.concept.isin(["vasopressor", "inotrope"])]
    timed = drugs[drugs.rate.notna()]
    rows, src, ov = ix.overlaps(timed.stay_id.to_numpy(), timed.event_time.to_numpy(), timed.end_time.to_numpy())
    rate = timed.rate.to_numpy()[src]
    member = timed.feature.astype(str).to_numpy()[src]
    ne_eq = np.zeros(n)
    for m, (group, mspec) in members.items():
        sel = member == m
        avg = np.bincount(rows[sel], weights=rate[sel] * ov[sel] / 60.0, minlength=n)  # 칸 평균 rate
        col = avg / w if m != "vasopressin" else avg  # mcg/kg/min (vasopressin은 U/min)
        cols[f"{m}_rate"] = np.where(has_input, col, np.nan)
        if group == "vasopressor":
            ne_eq += mspec["ne_factor"] * col
    cols["ne_eq"] = np.where(has_input & (ne_eq <= vaso_spec["max_ne_eq"]), ne_eq, np.nan)
    # 활성 분: 같은 stay의 모든 승압제·강심제 구간을 합집합으로 합친 뒤 칸과 겹친 분
    iv = drugs[["stay_id", "event_time", "end_time"]].copy()
    no_end = drugs.rate.isna()  # 종료 불확실·instant: 시작 칸에 1분 활성으로만 표시
    iv.loc[no_end, "end_time"] = iv.loc[no_end, "event_time"] + pd.Timedelta(minutes=1)
    iv = iv.sort_values(["stay_id", "event_time"])
    run_end = iv.groupby("stay_id").end_time.cummax().shift()
    new = (iv.stay_id != iv.stay_id.shift()) | (iv.event_time > run_end)
    iv["grp"] = new.cumsum()
    merged = iv.groupby("grp").agg(stay_id=("stay_id", "first"), s=("event_time", "min"), e=("end_time", "max"))
    r2, _, ov2 = ix.overlaps(merged.stay_id.to_numpy(), merged.s.to_numpy(), merged.e.to_numpy())
    vaso_minutes = np.minimum(np.bincount(r2, weights=ov2, minlength=n), 60.0)
    cols["vasoactive_minutes"] = np.where(has_input, vaso_minutes, np.nan)
    bolus = drugs[drugs.is_instant.fillna(False).astype(bool)]
    vb = np.zeros(n)
    if len(bolus):
        np.add.at(vb, ix.row_of(bolus.stay_id.to_numpy(), bolus.event_time.to_numpy()), 1)
    cols["vaso_bolus"] = np.where(has_input, (vb > 0).astype(float), np.nan)
    return cols


def _fluid_columns(adm: pd.DataFrame, ix: _Index, n: int, has_input: np.ndarray) -> dict[str, np.ndarray]:
    """수액 부피(mL): 구간 기록은 겹친 비율로 배분, instant·0분 기록은 시작 칸.

    소생 수액(fluid_ml = crystalloid + colloid, MDP action)과 약물 희석·운반 수액(carrier_ml)을 나눈다
    (events.carrier_mask). fluid_total_ml은 전체 IV 수액 부피.
    """
    cols: dict[str, np.ndarray] = {}
    fluid_parts = {"crystalloid": (adm.concept == "crystalloid") & (adm.feature == "crystalloid"),
                   "colloid": (adm.concept == "colloid") & (adm.feature == "colloid"),
                   "carrier": adm.feature.astype(str).str.endswith("_carrier"),
                   "rbc_transfusion": adm.concept == "rbc_transfusion"}
    for name, sel in fluid_parts.items():
        part = adm[sel & adm.value.notna() & adm.unit.astype(str).str.lower().eq("ml")]
        dur = (part.end_time - part.event_time).dt.total_seconds().to_numpy() / 60
        point = part.is_instant.fillna(False).astype(bool).to_numpy() | ~(dur > 0)
        vol = np.zeros(n)
        pp = part[point]
        np.add.at(vol, ix.row_of(pp.stay_id.to_numpy(), pp.event_time.to_numpy()), pp.value.to_numpy())
        ip = part[~point]
        r3, s3, ov3 = ix.overlaps(ip.stay_id.to_numpy(), ip.event_time.to_numpy(), ip.end_time.to_numpy())
        d3 = dur[~point][s3]
        np.add.at(vol, r3, ip.value.to_numpy()[s3] * ov3 / d3)
        cols[f"{name}_ml"] = np.where(has_input, vol, np.nan)
    cols["fluid_ml"] = cols["crystalloid_ml"] + cols["colloid_ml"]          # 소생 수액 (운반 수액 제외) — MDP action
    cols["fluid_total_ml"] = cols["fluid_ml"] + cols["carrier_ml"]          # 전체 IV 수액 부피
    return cols


def _active_after(ix: _Index, n: int, frame: pd.DataFrame, hours_active: float, zero: np.ndarray) -> np.ndarray:
    """기록 시각부터 hours_active 동안 1인 플래그. zero가 NaN인 행(그 테이블 기록이 없는 stay)은 NaN."""
    r, _, ov_ = ix.overlaps(frame.stay_id.to_numpy(), frame.event_time.to_numpy(),
                            (frame.event_time + pd.Timedelta(hours=hours_active)).to_numpy())
    a = np.zeros(n)
    np.maximum.at(a, r, (ov_ > 0).astype(float))
    return np.where(np.isnan(zero), np.nan, a)


def _procedure_columns(proc: pd.DataFrame, cmap: ConceptMap, ix: _Index, n: int, has_proc: np.ndarray,
                       zero_or_nan_proc: np.ndarray) -> dict[str, np.ndarray]:
    """procedure: 환기·RRT 구간 플래그, 혈액 배양(채취 후 active_hours) 플래그."""
    cols: dict[str, np.ndarray] = {}
    for name in ["invasive_ventilation", "rrt"]:
        part = proc[proc.concept == name]
        end = part.end_time.fillna(part.event_time)
        r4, _, ov4 = ix.overlaps(part.stay_id.to_numpy(), part.event_time.to_numpy(), end.to_numpy())
        a = np.zeros(n)
        np.maximum.at(a, r4, (ov4 > 0).astype(float))
        cols[name] = np.where(has_proc, a, np.nan)
    cols["blood_culture_recent"] = _active_after(ix, n, proc[proc.concept == "blood_culture"],
                                                 cmap.concepts["blood_culture"]["active_hours"], zero_or_nan_proc)
    return cols


def _urine_columns(ev: pd.DataFrame, ix: _Index, n: int) -> dict[str, np.ndarray]:
    """소변(mL/칸): urine + (irrigant 포함 배출 − irrigant 주입). 기록 없는 칸은 NaN (PDF p.8)."""
    out = ev[(ev.record_kind == "output") & ev.value.notna()].copy()
    out["row"] = ix.row_of(out.stay_id.to_numpy(), out.event_time.to_numpy())
    urine = out[out.feature == "urine"].groupby("row").value.sum()
    plus = out[out.feature == "urine_plus_irrigant"].groupby("row").value.sum()
    irr_in = out[out.feature == "irrigant_in"].groupby("row").value.sum()
    net = (plus - irr_in.reindex(plus.index)).where(lambda s: s >= 0)  # irrigant IN 없으면 NaN
    u = np.full(n, np.nan)
    u[urine.index.to_numpy()] = urine.to_numpy()
    has_net = net.dropna()
    u[has_net.index.to_numpy()] = np.nan_to_num(u[has_net.index.to_numpy()]) + has_net.to_numpy()
    bad_net = net.index[net.isna()].to_numpy()
    u[bad_net] = np.nan
    cnt = np.zeros(n, np.int32)
    c = out[out.feature.isin(["urine", "urine_plus_irrigant"])].groupby("row").size()
    cnt[c.index.to_numpy()] = c.to_numpy()
    return {"urine_ml": u, "urine_count": cnt}
