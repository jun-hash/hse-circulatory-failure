"""Run original Task 1 functions on whole patients in memory-bounded batches."""
from pathlib import Path
import argparse
import copy
import json
import tempfile
import duckdb
import pandas as pd
import pyarrow.parquet as pq
from src import io, eda
from src.preprocessing.concept_mapping import load_concept_map
from src.preprocessing.events import build_events
from src.preprocessing.refining import refine_events
from src.preprocessing.timeline import build_timelines, fit_train_stats
from src.preprocessing.splits import make_splits
from src.preprocessing.labels import annotate_states, build_labels, label_summary

ROOT = Path(__file__).resolve().parent

def run(raw, out, work):
    db = duckdb.connect()
    db.execute("set threads=3")
    db.execute("set memory_limit='1500MB'")
    for name, expected in io.EXPECTED_ROWS.items():
        path = raw / (name + '.parquet')
        assert pq.ParquetFile(path).metadata.num_rows == expected
        db.read_parquet(str(path)).create_view(name)
    st = db.sql('from static').df()
    items = db.sql('from d_items').df()
    used = {t:set(db.sql(f'select distinct itemid from {t}').df().itemid) for t in ['observation','input','output','procedure']}
    cmap = load_concept_map(ROOT/'config/concept_map.yaml',items,used)
    assert len(cmap.concepts)==41
    config = lambda name: io.load_config(name,ROOT)
    task = config('task')
    splits = make_splits(st,task['seed'],tuple(task['split']['ratios']),out/'splits/patient_splits.csv')
    batches=16
    for table in used:
        ids=','.join(map(str,cmap.itemids(table)))
        db.execute(f"copy (select *, subject_id % {batches} as batch from {table} where itemid in ({ids})) to '{work/table}' (format parquet,partition_by(batch))")
    documented={t:set(db.sql(f"select distinct stay_id from {t} where stay_id is not null "+("and record_type='administration'" if t=='input' else '')).df().stay_id) for t in ['input','procedure']}
    waterfalls=[]
    weights=[]
    for i in range(batches):
        tables={t:io._normalize_times(pd.read_parquet(work/t/f'batch={i}'),t) for t in used}
        tables['static']=st[st.subject_id%batches==i]
        events=build_events(tables,tables.pop('observation'),cmap)
        refined,wf=refine_events(events,config('refining'),cmap,tables['static'])
        waterfalls.append(wf)
        weights.append(refined[refined.concept=='weight'])
        refined.to_parquet(work/f'events_refined-{i}.parquet',index=False)
        print('refined',i,len(refined),flush=True)
    stats=fit_train_stats(pd.concat(weights),st,splits.train,cmap)
    io.save_frame(pd.concat(waterfalls).groupby(['step','effect','concept'],as_index=False).n.sum(),out/'eda/refining_waterfall.csv')
    (out/'eda/weight_medians.json').write_text(json.dumps(stats.weight_median_kg))
    for i in range(batches):
        sub=st[st.subject_id%batches==i]
        ref=pd.read_parquet(work/f'events_refined-{i}.parquet')
        grid=build_timelines(ref,sub,config('timeline'),cmap,stats,documented)
        cfg=config('labeling')
        state=annotate_states(grid,ref,cfg)
        lab=build_labels(state,sub,cfg)
        cfg3=copy.deepcopy(cfg)
        cfg3['circulatory_failure']['states']=3
        lab3=build_labels(annotate_states(grid,ref,cfg3),sub,cfg3)
        for name,frame in [('grid',grid),('states',state),('labels',lab),('labels3',lab3)]:
            frame.to_parquet(work/f'{name}-{i}.parquet',index=False)
        print('grid',i,len(grid),flush=True)
    (out/'cache').mkdir(exist_ok=True)
    for name in ['events_refined','grid','states','labels','labels3']:
        path=work/f'{name}-*.parquet'
        target=out/'cache'/f'{name}.parquet'
        if name=='labels3':
            target=work/'three.parquet'
        db.execute(f"copy (from '{path}') to '{target}' (format parquet, compression zstd)")
    for name,path in [('label_summary',out/'cache/labels.parquet'),('label_summary_3state',work/'three.parquet')]:
        labels=pd.read_parquet(path)
        io.save_frame(label_summary(labels,splits.to_frame()),out/f'eda/{name}.csv')
    labs=pd.read_parquet(out/'cache/labels.parquet')
    io.save_frame(eda.cohort_table(st,labs,splits.to_frame()),out/'eda/cohort_table.csv')
    from task1_audit import audit
    audit(db,out,work,cmap,items)
    from task1_checks import check, summarize_sources
    check(raw,out)
    summarize_sources(raw,out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('raw',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        run(args.raw.resolve(),args.out.resolve(),Path(tmp))
