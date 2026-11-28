"""Task 2 DL 스모크 테스트: 표본 2만/8천 시점으로 DL 3종을 1 epoch씩 학습해 시간과 오류만 본다.

실행: 레포 루트에서 `uv run python scripts/smoke_models.py` (전처리 캐시 필요)
torch만 import한다. lightgbm과 같은 프로세스에서 쓰면 libomp 충돌이 난다 (src/__init__.py).
"""
import sys, pathlib, time; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src.modeling.inputs import prepare_prediction_inputs
from src.modeling.neural import NeuralModel
t=time.time()
grid=pd.read_parquet("output/cache/grid.parquet"); labels=pd.read_parquet("output/cache/labels.parquet")
static=pd.read_parquet("dataset/static.parquet"); splits=pd.read_csv("output/splits/patient_splits.csv")
d=prepare_prediction_inputs(grid,labels,static,splits); print("inputs",d.X_tab.shape, round(time.time()-t))
tr,va=d.idx("train"),d.idx("validation")
rng=np.random.default_rng(0); trs=rng.choice(tr,20000,replace=False); vas=rng.choice(va,8000,replace=False)
y=d.meta.label.to_numpy()
for k in ["grud","lstm","transformer"]:
    t=time.time(); m=NeuralModel(k,max_epochs=1).fit(d,trs,vas); print(k, round(time.time()-t))
