"""Task 1 데이터 입구: 과제 데이터 6개 parquet을 읽는 유일한 모듈 (스펙 §5 S1).

- 입력: dataset/{static,d_items,observation,input,output,procedure}.parquet, config/*.yaml
- 출력: 테이블별 DataFrame (시간 열은 datetime64[us]로 통일. observation.charttime은 원본이 ns)
- observation(약 9,300만 행)은 통째로 읽지 않는다. itemid 필터(pyarrow predicate pushdown)로만 읽는다.
- 전체 로드 시 행 수를 docs/data_profile.md 값과 대조해 데이터가 바뀌었으면 멈춘다.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Collection, Sequence

import pandas as pd
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import yaml

TABLES = ("static", "d_items", "input", "output", "procedure")
TIME_COLUMNS = {
    "static": ["intime", "outtime", "admittime", "dischtime", "deathtime"],
    "input": ["starttime", "endtime"],
    "output": ["charttime"],
    "procedure": ["starttime", "endtime"],
    "observation": ["charttime"],
}
# docs/data_profile.md 에서 측정한 행 수. 다르면 데이터가 바뀐 것이므로 멈춘다.
EXPECTED_ROWS = {"observation": 92_958_384, "input": 4_597_424, "output": 689_467,
                 "procedure": 414_532, "static": 7_340, "d_items": 36_365}


class SchemaMismatchError(RuntimeError):
    """테이블 행 수가 기대값과 다를 때."""


def load_config(name: str, root: Path | str = ".") -> dict:
    """config/{name}.yaml을 dict로 읽는다."""
    with (Path(root) / "config" / f"{name}.yaml").open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _normalize_times(frame: pd.DataFrame, table: str) -> pd.DataFrame:
    for column in TIME_COLUMNS.get(table, []):
        if column in frame:
            frame[column] = frame[column].astype("datetime64[us]")
    return frame


def load_tables(dataset_dir: Path | str, subjects: Sequence[int] | None = None) -> dict[str, pd.DataFrame]:
    """observation을 제외한 5개 테이블을 읽는다. subjects가 있으면 그 환자만 (스모크용, 행 수 검증 생략)."""
    dataset_dir = Path(dataset_dir)
    tables = {}
    for table in TABLES:
        filters = None
        if subjects is not None and table != "d_items":
            filters = [("subject_id", "in", list(map(int, subjects)))]
        frame = pd.read_parquet(dataset_dir / f"{table}.parquet", filters=filters)
        tables[table] = _normalize_times(frame, table)
    if subjects is None:
        for table, frame in tables.items():
            if len(frame) != EXPECTED_ROWS[table]:
                raise SchemaMismatchError(f"{table}: {len(frame):,} rows, expected {EXPECTED_ROWS[table]:,}")
    return tables


def read_observation(dataset_dir: Path | str, itemids: Collection[int],
                     subjects: Sequence[int] | None = None,
                     columns: Sequence[str] | None = None) -> pd.DataFrame:
    """observation에서 주어진 itemid 행만 읽는다 (pyarrow predicate pushdown). 빈 itemids는 거부한다."""
    if not itemids:
        raise ValueError("itemids must not be empty; reading the full observation table is not allowed")
    dataset = ds.dataset(Path(dataset_dir) / "observation.parquet", format="parquet")
    expression = ds.field("itemid").isin(sorted(int(i) for i in itemids))
    if subjects is not None:
        expression = expression & ds.field("subject_id").isin(list(map(int, subjects)))
    table = dataset.to_table(filter=expression, columns=list(columns) if columns else None)
    return _normalize_times(table.to_pandas(), "observation")


def observation_row_count(dataset_dir: Path | str) -> int:
    """observation.parquet의 행 수 (parquet 메타데이터만 읽음)."""
    return pq.ParquetFile(Path(dataset_dir) / "observation.parquet").metadata.num_rows


def save_frame(frame: pd.DataFrame, path: Path | str) -> None:
    """.csv(사람이 읽는 요약, utf-8-sig) 또는 .parquet(데이터)로 저장. 상위 폴더는 자동 생성."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".csv":
        frame.to_csv(path, index=False, encoding="utf-8-sig")
    elif path.suffix == ".parquet":
        frame.to_parquet(path, index=False)
    else:
        raise ValueError("Use .parquet for data or .csv for human-readable summaries")


def config_hash(*objects) -> str:
    """객체들의 JSON 직렬화 SHA-256 앞 12자리 (캐시 키용)."""
    payload = json.dumps(objects, sort_keys=True, default=str).encode()
    return hashlib.sha256(payload).hexdigest()[:12]
