"""Task 4 MDP만 실행 (전처리 캐시와 output/phenotyping_cf/assignments.csv 필요).

실행: 레포 루트에서 `uv run python scripts/run_task4.py` → output/rl/
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src.tasks import task4_policy
grid=pd.read_parquet("output/cache/grid.parquet"); labels=pd.read_parquet("output/cache/labels.parquet")
static=pd.read_parquet("dataset/static.parquet"); splits=pd.read_csv("output/splits/patient_splits.csv")
cf=pd.read_csv("output/phenotyping_cf/assignments.csv", index_col=0).cf_phenotype
r=task4_policy.run(grid, labels, static, splits, pathlib.Path("output"), cf_assign=cf)
