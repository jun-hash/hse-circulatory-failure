"""Task 1 전처리 파이프라인 진입점: raw → events → refined → splits → grid → states → labels.

- 입력: dataset/*.parquet, config/{concept_map,refining,timeline,labeling,task}.yaml
- 출력:
  - output/cache/{events_refined,grid,states,labels,item_coverage}.parquet (재생성 가능한 캐시)
  - output/splits/patient_splits.csv, split_meta.json
  - output/eda/{refining_waterfall,label_summary,label_summary_3state,label_definition_sensitivity}.csv
- notebook.ipynb는 run_preprocessing()을 한 번 부르고 결과 dict를 Task 1–4에 넘긴다.
- 정제된 EVENTS는 캐시가 있으면 재사용한다 (force=True면 다시 만든다). grid·라벨은 매번 다시 만든다.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from . import io
from .preprocessing.concept_mapping import ConceptMap, load_concept_map
from .preprocessing.events import build_events
from .preprocessing.refining import refine_events
from .preprocessing.splits import make_splits
from .preprocessing.timeline import build_timelines, fit_train_stats
from .preprocessing import labels as labels_mod

ROOT = Path(__file__).resolve().parents[1]


def _log(msg: str, t0: float) -> None:
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


def observation_itemids(dataset_dir: Path) -> set[int]:
    """observation에 실제로 기록된 itemid 집합 (row group 단위로 itemid 열만 읽음, 결과는 캐시)."""
    cache = ROOT / "output/cache/observation_itemids.json"
    if cache.exists():
        return set(json.loads(cache.read_text()))
    pf = pq.ParquetFile(dataset_dir / "observation.parquet")
    ids: set[int] = set()
    for rg in range(pf.num_row_groups):
        ids |= set(pf.read_row_group(rg, columns=["itemid"]).column(0).to_numpy().tolist())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sorted(ids)))
    return ids


def _item_coverage(tables: dict[str, pd.DataFrame], dataset_dir: Path, out: Path) -> pd.DataFrame:
    """모든 itemid의 테이블별 기록 수·stay 수 (Phase 1 d_items 검색과 concept_candidates.csv의 근거)."""
    path = out / "cache/item_coverage.parquet"
    if path.exists():
        return pd.read_parquet(path)
    pf = pq.ParquetFile(dataset_dir / "observation.parquet")
    rows, pairs = [], []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=["itemid", "stay_id"]).to_pandas()
        rows.append(t.groupby("itemid").size())
        pairs.append(t.dropna().drop_duplicates())
    obs = pd.DataFrame({"rows": pd.concat(rows).groupby(level=0).sum(),
                        "stays": pd.concat(pairs).drop_duplicates().groupby("itemid").size()}).fillna(0).astype(int).reset_index().assign(table="observation")
    pieces = [obs] + [tables[n].groupby("itemid").agg(rows=("subject_id", "size"), stays=("stay_id", "nunique")).reset_index().assign(table=n)
                      for n in ["input", "output", "procedure"]]
    cov = pd.concat(pieces).merge(tables["d_items"], on="itemid", how="left")
    io.save_frame(cov, path)
    return cov


def load_cmap(tables: dict[str, pd.DataFrame], dataset_dir: Path) -> ConceptMap:
    """config/concept_map.yaml을 읽고, 실제 기록된 itemid와 대조해 검증한 ConceptMap을 돌려준다."""
    used = {t: set(tables[t].itemid.unique()) for t in ["input", "output", "procedure"]}
    used["observation"] = observation_itemids(dataset_dir)
    return load_concept_map(ROOT / "config/concept_map.yaml", tables["d_items"], used)


def label_sensitivity(grid: pd.DataFrame, refined: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame,
                      labels: pd.DataFrame, out: Path) -> pd.DataFrame:
    """라벨 정의 민감도: Hyland 3-state, 실습식 보수 규칙(미래 8h에 판단 불가 시간이 있으면 제외).

    출력: output/eda/label_summary_3state.csv, output/eda/label_definition_sensitivity.csv
    """
    cfg3 = copy.deepcopy(io.load_config("labeling", ROOT)); cfg3["circulatory_failure"]["states"] = 3
    lab3 = labels_mod.build_labels(labels_mod.annotate_states(grid, refined, cfg3), static, cfg3)
    s3 = labels_mod.label_summary(lab3, splits_frame); s3.insert(0, "definition", "hyland_3state")
    io.save_frame(s3, out / "eda/label_summary_3state.csv")
    e = labels.circulatory_failure_eligible
    cons = labels[e & labels.future_unknown_hours.eq(0)]
    rows = [{"definition": "2state_main", "eligible": int(e.sum()), "positive": int(labels.circulatory_failure_label.eq(1).sum())},
            {"definition": "2state_conservative_future", "eligible": len(cons), "positive": int(cons.circulatory_failure_label.eq(1).sum())},
            {"definition": "hyland_3state", "eligible": int(lab3.circulatory_failure_eligible.sum()), "positive": int(lab3.circulatory_failure_label.eq(1).sum())}]
    r = pd.DataFrame(rows); r["positive_rate"] = r.positive / r.eligible
    io.save_frame(r, out / "eda/label_definition_sensitivity.csv")
    return r


def run_preprocessing(dataset_dir: Path | str = ROOT / "dataset", out: Path | str = ROOT / "output", force: bool = False) -> dict:
    """Task 1 전처리 전체를 실행한다.

    반환 dict 키: coverage, tables, cmap, refined, splits, train_stats, grid, states, labels, label_summary
    """
    t0 = time.time()
    dataset_dir, out = Path(dataset_dir), Path(out)
    task = io.load_config("task", ROOT)
    tables = io.load_tables(dataset_dir)
    _log("tables loaded", t0)
    cmap = load_cmap(tables, dataset_dir)
    # 1) 원본 → EVENTS → 정제 (캐시)
    refined_path = out / "cache/events_refined.parquet"
    config_id = io.config_hash(cmap.concepts, io.load_config("refining", ROOT), "task1-v41")
    version_path = refined_path.with_suffix(".version")
    if refined_path.exists() and version_path.exists() and version_path.read_text() == config_id and not force:
        refined = pd.read_parquet(refined_path)
    else:
        obs = io.read_observation(dataset_dir, cmap.itemids("observation"),
                                  columns=["stay_id", "hadm_id", "subject_id", "itemid", "charttime", "value", "unit"])
        events = build_events(tables, obs, cmap)
        _log(f"events built: {len(events):,}", t0)
        refined, waterfall = refine_events(events, yaml.safe_load((ROOT / "config/refining.yaml").read_text()), cmap, tables["static"])
        io.save_frame(refined, refined_path)
        version_path.write_text(config_id)
        io.save_frame(waterfall, out / "eda/refining_waterfall.csv")
        _item_coverage(tables, dataset_dir, out)
    _log(f"refined events: {len(refined):,}", t0)
    # 2) 환자 단위 분할, train에서만 fit하는 통계 (체중 median)
    splits = make_splits(tables["static"], seed=task["seed"], ratios=tuple(task["split"]["ratios"]),
                         path=out / "splits/patient_splits.csv")
    stats = fit_train_stats(refined, tables["static"], splits.train, cmap)
    # 3) 1시간 grid. input·procedure 기록이 있는 stay만 "무기록 = 0"으로 본다
    documented = {"input": set(tables["input"].loc[tables["input"].record_type.eq("administration"), "stay_id"].dropna().astype(int)),
                  "procedure": set(tables["procedure"].stay_id.dropna().astype(int))}
    grid = build_timelines(refined, tables["static"], io.load_config("timeline", ROOT), cmap, stats, documented)
    _log(f"grid built: {grid.shape}", t0)
    # 4) 순환부전 상태 → 라벨
    states = labels_mod.annotate_states(grid, refined, io.load_config("labeling", ROOT))
    labels = labels_mod.build_labels(states, tables["static"], io.load_config("labeling", ROOT))
    grid.to_parquet(out / "cache/grid.parquet", index=False)
    states.to_parquet(out / "cache/states.parquet", index=False)
    labels.to_parquet(out / "cache/labels.parquet", index=False)
    summary = labels_mod.label_summary(labels, splits.to_frame())
    io.save_frame(summary, out / "eda/label_summary.csv")
    _log("labels built", t0)
    label_sensitivity(grid, refined, tables["static"], splits.to_frame(), labels, out)
    coverage = _item_coverage(tables, dataset_dir, out)
    return {"coverage": coverage, "tables": tables, "cmap": cmap, "refined": refined, "splits": splits, "train_stats": stats,
            "grid": grid, "states": states, "labels": labels, "label_summary": summary}
