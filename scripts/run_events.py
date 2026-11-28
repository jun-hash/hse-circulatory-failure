"""Task 1 EVENTS 생성 + 정제만 실행 (pipeline.run_preprocessing의 앞부분).

실행: 레포 루트에서 `uv run python scripts/run_events.py [observation_itemids.json]`
출력: output/cache/events_refined.parquet, output/eda/refining_waterfall.csv
"""
import sys, pathlib, time; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import yaml
from src import io
from src.preprocessing.concept_mapping import load_concept_map
from src.preprocessing.events import build_events
from src.preprocessing.refining import refine_events
t=time.time()
T = io.load_tables("dataset")
used = {t_: set(T[t_].itemid.unique()) for t_ in ["input","output","procedure"]}
import json; used["observation"] = set(json.load(open(sys.argv[1]))) if len(sys.argv)>1 else None
used = {k:v for k,v in used.items() if v}
cmap = load_concept_map("config/concept_map.yaml", T["d_items"], used)
print({k: len(v) for k,v in cmap.tag_itemids.items()})
obs = io.read_observation("dataset", cmap.itemids("observation"), columns=["stay_id","hadm_id","subject_id","itemid","charttime","value","unit"])
ev = build_events(T, obs, cmap); print("events", len(ev), round(time.time()-t))
refined, wf = refine_events(ev, yaml.safe_load(open("config/refining.yaml")), cmap, T["static"])
print("refined", len(refined), round(time.time()-t))
io.save_frame(refined, "output/cache/events_refined.parquet")
io.save_frame(wf, "output/eda/refining_waterfall.csv")
print(wf.groupby(["step","effect"]).n.sum().to_string())
