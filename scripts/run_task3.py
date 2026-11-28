import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src.tasks import task3_phenotyping
grid=pd.read_parquet("output/cache/grid.parquet"); labels=pd.read_parquet("output/cache/labels.parquet")
static=pd.read_parquet("dataset/static.parquet"); splits=pd.read_csv("output/splits/patient_splits.csv")
pd.set_option("display.width",250)
r=task3_phenotyping.run_cf(grid, labels, static, splits, pathlib.Path("output"))
print(pd.read_csv("output/phenotyping_cf/k_selection.csv").round(3).to_string())
print(r["summary"].round(2).T.to_string())
print(pd.read_csv("output/phenotyping_cf/cluster_centers_z.csv",index_col=0).round(2).T.to_string())
