"""Task 1 (Phase 1 보조): 모든 itemid의 테이블별 기록 수와 stay 커버리지 (d_items 검색의 기초 표).

실행: 레포 루트에서 `uv run python scripts/item_coverage.py` → output/cache/item_coverage.parquet
(pipeline.run_preprocessing()도 같은 표를 캐시가 없을 때 만든다.)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd, pyarrow.parquet as pq
from src import io

T = io.load_tables("dataset")
pieces = []
pf = pq.ParquetFile("dataset/observation.parquet")
pairs = []
for rg in range(pf.num_row_groups):
    t = pf.read_row_group(rg, columns=["itemid", "stay_id"]).to_pandas()
    pairs.append(t.groupby("itemid").agg(rows=("stay_id", "size")).reset_index())
    pairs.append(t.dropna().drop_duplicates()[["itemid", "stay_id"]].assign(rows=-1))
allp = pd.concat(pairs)
rows = allp[allp.rows >= 0].groupby("itemid").rows.sum()
stays = allp[allp.rows < 0].drop_duplicates(["itemid", "stay_id"]).groupby("itemid").size()
obs = pd.DataFrame({"rows": rows, "stays": stays}).fillna(0).astype(int).reset_index().assign(table="observation")
pieces.append(obs)
for name in ["input", "output", "procedure"]:
    f = T[name]
    g = f.groupby("itemid").agg(rows=("subject_id", "size"), stays=("stay_id", "nunique")).reset_index().assign(table=name)
    pieces.append(g)
cov = pd.concat(pieces).merge(T["d_items"], on="itemid", how="left")
cov["stay_frac"] = cov.stays / len(T["static"])
io.save_frame(cov, "output/cache/item_coverage.parquet")
print(cov.groupby("table").size())
