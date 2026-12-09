"""Task 4 MDP만 실행한다. Task 1 결과물(grid·labels·static·patient_splits)만 있으면 된다.

실행 (code 폴더에서):
    python scripts/run_task4.py <Task 1 data 폴더> <출력 폴더> [Task 3 표현형 할당 csv]

- Task 1 data 폴더: grid.parquet, labels.parquet, static.parquet, patient_splits.csv
  (팀 저장소 구조라면 output/cache + dataset + output/splits에서 모아 둔 폴더)
- 표현형 할당 csv(선택): index = stay_id, 열 phenotype (팀 폴더 HSE_Task3/data/phenotype_assignments.csv).
  기준 저장소 형식의 열 cf_phenotype도 받는다.
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd

from src.tasks import task4_policy

data, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
cf = None
if len(sys.argv) > 3:
    a = pd.read_csv(sys.argv[3], index_col=0, encoding="utf-8-sig")
    cf = a["phenotype"] if "phenotype" in a.columns else a["cf_phenotype"]
grid = pd.read_parquet(data / "grid.parquet")
labels = pd.read_parquet(data / "labels.parquet")
static = pd.read_parquet(data / "static.parquet")
splits = pd.read_csv(data / "patient_splits.csv")
task4_policy.run(grid, labels, static, splits, out, cf_assign=cf)
