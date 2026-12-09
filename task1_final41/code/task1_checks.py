from pathlib import Path
import duckdb
import pandas as pd
import pyarrow.parquet as pq

def check(raw,out):
    db=duckdb.connect()
    for name in ['grid','labels','states','events_refined']:
        path=out/'cache'/f'{name}.parquet'
        db.read_parquet(str(path)).create_view(name)
        if name!='events_refined':
            keys=pq.read_table(path,columns=['stay_id','timestamp']).to_pandas()
            if name=='grid':
                reference=keys
            else:
                assert reference.equals(keys)
    db.read_parquet(str(raw/'observation.parquet')).create_view('obs')
    db.read_parquet(str(raw/'static.parquet')).create_view('st')
    sql="""with w as(select o.stay_id,charttime,case when itemid=3021 then .45359237 else 1 end*try_cast(value as double) kg,intime,outtime,admittime,dischtime from obs o join st using(stay_id) where itemid in(257,2558,3020,3021))
    select count(distinct stay_id) filter(where kg between 20 and 400) raw_valid_stays,count(distinct stay_id) filter(where kg between 20 and 400 and charttime between intime and outtime and charttime between admittime and dischtime) valid_in_window from w"""
    db.sql(sql).df().to_csv(out/'eda/weight_windows.csv',index=False)
    db.sql("""select count(*) filter(where weight_imputed and greatest(norepinephrine_rate,epinephrine_rate,dopamine_rate,phenylephrine_rate,dobutamine_rate,milrinone_rate)>0) affected_bins,count(distinct stay_id) filter(where weight_imputed and greatest(norepinephrine_rate,epinephrine_rate,dopamine_rate,phenylephrine_rate,dobutamine_rate,milrinone_rate)>0) affected_stays,count(*) filter(where ne_eq is null and norepinephrine_rate is not null) above_ne_cap from grid""").df().to_csv(out/'eda/weight_dose_impact.csv',index=False)
    db.sql("""with sides as(select stay_id,event_time,count(distinct itemid) sides,min(value) lo,max(value) hi from events_refined where concept='capillary_refill' group by 1,2) select count(*) assessments,count(*) filter(where sides=2) bilateral,count(*) filter(where sides=2 and lo<>hi) discordant from sides""").df().to_csv(out/'eda/refill_pairs.csv',index=False)
if __name__=='__main__':
    import sys
    check(*map(Path,sys.argv[1:]))

def summarize_sources(raw,out):
    db=duckdb.connect()
    for name in ['grid','events_refined']:
        db.read_parquet(str(out/'cache'/f'{name}.parquet')).create_view(name)
    db.read_parquet(str(raw/'observation.parquet')).create_view('obs')
    ids=pd.read_csv(out/'eda/item_coverage.csv').query("source=='observation'")[['itemid','concept']]
    db.register('ids',ids)
    db.sql("""select concept,count(*) raw_rows,count(*) filter(where value is null or trim(value) in ('','___')) missing_or_redacted,100*count(*) filter(where value is null or trim(value) in ('','___'))/count(*) raw_missing_or_redacted_pct from obs join ids using(itemid) group by concept order by concept""").df().to_csv(out/'eda/raw_measurement_missing.csv',index=False)
    db.sql("""with w as(select distinct stay_id from obs where itemid in(257,2558,3020,3021) and try_cast(value as double)*case when itemid=3021 then .45359237 else 1 end between 20 and 400) select count(distinct stay_id) raw_no_weight,count(distinct stay_id) filter(where greatest(norepinephrine_rate,epinephrine_rate,dopamine_rate,phenylephrine_rate,dobutamine_rate,milrinone_rate)>0) with_weight_based_rate from grid anti join w using(stay_id)""").df().to_csv(out/'eda/raw_weight_dose_impact.csv',index=False)
    db.sql("""with outlier as(select subject_id,stay_id,event_time,value flagged_kg from events_refined where concept='weight' and value in(301,335)) select flagged_kg,e.itemid,e.unit,count(*) records,min(e.value) min_kg,median(e.value) median_kg,max(e.value) max_kg from outlier o join events_refined e using(subject_id) where concept='weight' group by all order by 1,2""").df().to_csv(out/'eda/extreme_weight_context.csv',index=False)
