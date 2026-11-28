import sys, pathlib, time; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from src import io
from src.modeling.inputs import prepare_prediction_inputs
from src.modeling.prediction import NeuralModel, LightGBMModel, LogisticModel
t=time.time()
grid=pd.read_parquet("output/cache/grid.parquet"); labels=pd.read_parquet("output/cache/labels.parquet")
static=pd.read_parquet("dataset/static.parquet"); splits=pd.read_csv("output/splits/patient_splits.csv")
d=prepare_prediction_inputs(grid,labels,static,splits); print("inputs",d.X_tab.shape, round(time.time()-t))
tr,va=d.idx("train"),d.idx("validation")
rng=np.random.default_rng(0); trs=rng.choice(tr,20000,replace=False); vas=rng.choice(va,8000,replace=False)
y=d.meta.label.to_numpy()
for k in ["grud","lstm","transformer"]:
    t=time.time(); m=NeuralModel(k,max_epochs=1).fit(d,trs,vas); print(k, round(time.time()-t))
