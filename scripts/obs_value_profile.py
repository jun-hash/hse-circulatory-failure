"""Task 1 (Phase 1 보조): 후보 observation itemid의 값 분포·단위·비숫자 값 프로파일 (concept 병합·outlier 범위 근거).

실행: 레포 루트에서 `uv run python scripts/obs_value_profile.py` → 표 출력, output/cache/obs_selected_raw.parquet
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src import io
ids=[2,4,15,374,5,16,375,6,17,19,26,54,55,47,87,88,10,391,1270,1271,1272,1273,1274,39,1377,378,1404,495,1441,398,1364,32,1452,72,1306,20,1311,74,1286,490,1361,489,1395,22,1430,40,1385,2948,3020,3021,257,2558]
o=io.read_observation("dataset", ids, columns=["stay_id","itemid","charttime","value","unit"])
print("rows", len(o))
o["num"]=pd.to_numeric(o.value.str.replace(r"^\s*[<>]=?\s*","",regex=True), errors="coerce")
d=pd.read_parquet("dataset/d_items.parquet").set_index("itemid").label
rows=[]
for i,g in o.groupby("itemid"):
    u=g.unit.fillna("NA").value_counts()
    nonnum=g.num.isna().mean()
    top_text=g.loc[g.num.isna(),"value"].value_counts().head(3).to_dict()
    q=g.num.quantile([.001,.01,.5,.99,.999]).round(2).tolist()
    rows.append(dict(itemid=i,label=d.get(i,"")[:28],rows=len(g),stays=g.stay_id.nunique(),units=dict(u.head(3)),nonnum=round(nonnum,3),q=q,text=top_text))
pd.set_option("display.width",300); pd.set_option("display.max_colwidth",60)
print(pd.DataFrame(rows).to_string(index=False))
o.to_parquet("output/cache/obs_selected_raw.parquet")
