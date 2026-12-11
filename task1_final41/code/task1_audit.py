"""Compute cohort-wide QC against saved Parquets (DuckDB column projection)."""
import json
from pathlib import Path
import pandas as pd
from src import eda, io
from src.modeling.inputs import DYNAMIC

def audit(db,out,work,cmap,items):
    q=lambda sql: db.sql(sql).df()
    folder=out/'eda'
    def save(name,df):
        io.save_frame(df,folder/(name+'.csv'))
        return df
    for name in ['events_refined','grid','states','labels']:
        db.read_parquet(str(out/'cache'/f'{name}.parquet')).create_view(name)
    db.execute('create view events as from events_refined')
    db.execute('create view onset as select stay_id,bool_or(first_onset is not null) cf from labels group by 1')
    iv=save('measurement_intervals',q("""with t as(select distinct concept,stay_id,event_time from events where record_kind='measurement' and value is not null), g as(select concept, epoch(event_time-lag(event_time) over(partition by concept,stay_id order by event_time))/3600 h from t) select concept,count(h) intervals,quantile_cont(h,.5) median_h,quantile_cont(h,.75) p75_h,quantile_cont(h,.9) p90_h from g group by 1 order by 1"""))
    names=[f for f in eda.NUMERIC_ORDER if f+'_raw' in db.table('grid').columns]
    rs=[]
    for f in names:
        rs.append(q(f"""select '{f}' variable,cf,count(*) grid_rows,count({f}_raw) observed_bins,count({f}) available_bins,count(distinct stay_id) stays,count(distinct stay_id) filter(where {f}_observed) observed_stays from grid join onset using(stay_id) group by cf"""))
    groups=save('missing_by_onset',pd.concat(rs))
    sums=groups.groupby('variable').sum(numeric_only=True)
    sums['hours_missing_raw_pct']=100*(1-sums.observed_bins/sums.grid_rows)
    sums['hours_missing_after_ffill_pct']=100*(1-sums.available_bins/sums.grid_rows)
    desc=q("""select feature variable,count(value) records,count(distinct subject_id) patients,avg(value) mean,stddev(value) std,min(value) min,quantile_cont(value,.25) q25,median(value) median,quantile_cont(value,.75) q75,max(value) max from events where record_kind='measurement' and value is not null group by 1""")
    measured=desc.merge(sums.reset_index(),how='left').drop(columns=['cf'],errors='ignore')
    treatments=[]
    for f in ['ne_eq','fluid_ml','urine_ml','antibiotic_active','invasive_ventilation','rrt','blood_culture_recent']:
        treatments.append(q(f"""select '{f}' variable, count(*) filter(where {f}>0) records,
            avg({f}) filter(where {f}>0) mean,median({f}) filter(where {f}>0) median,
            100*(1-count({f})/count(*)) hours_missing_after_ffill_pct from grid"""))
    vs=save('variable_stats',pd.concat([measured,*treatments],ignore_index=True))
    eda.fig_missingness(vs,out/'figures/eda_missingness.png')
    eda.fig_intervals(iv,out/'figures/eda_intervals.png')
    obs=q("select feature,record_kind,value from events where feature in ('anion_gap','base_excess','inr','albumin','capillary_refill') and value is not null")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    for ax,(name,g) in zip(axes.flat,obs.groupby('feature')):
        ax.hist(g.value,bins=35 if name!='capillary_refill' else [-.5,.5,1.5])
        ax.set_title(name)
    axes.flat[-1].axis('off')
    fig.tight_layout()
    fig.savefig(out/'figures/new_distributions.png')
    plt.close(fig)
    mapping=pd.DataFrame([(n,s['table'],i) for n,s in cmap.concepts.items() for i in cmap.concept_itemids(n)],columns=['concept','source','itemid'])
    db.register('mapping',mapping)
    raw=pd.concat([q(f"select m.concept,m.source,o.itemid,count(*) raw_rows,count(distinct o.stay_id) raw_stays from {t} o join mapping m using(itemid) where source='{t}' group by all") for t in ['observation','input','procedure','output']])
    final=q("select itemid,count(*) refined_rows,count(distinct stay_id) refined_stays from events group by 1")
    save('item_coverage',raw.merge(final,how='left').merge(items[['itemid','label']]).fillna(0))
    obs_loss=q("""with r as(select concept,cf,count(*) raw_rows from observation join mapping using(itemid) join onset using(stay_id) where source='observation' group by all), e as(select concept,cf,count(*) kept_rows from events join onset using(stay_id) where source_table='observation' group by all) select *,100*(1-kept_rows/raw_rows) loss_pct from r join e using(concept,cf) order by concept,cf""")
    save('observation_loss_by_onset',obs_loss)
    subject_loss=q("""with p as(select subject_id,bool_or(first_onset is not null) ever_cf from labels group by 1), r as(select ever_cf,count(*) raw_rows from observation join mapping using(itemid) join p using(subject_id) where source='observation' group by 1),e as(select ever_cf,count(*) kept_rows from events join p using(subject_id) where source_table='observation' group by 1) select *,100*(1-kept_rows/raw_rows) loss_pct from r join e using(ever_cf)""")
    save('observation_loss_by_patient',subject_loss)
    rows=[]
    for name,spec in cmap.concepts.items():
        if spec['table']=='static':
            for col in spec.get('columns',[spec.get('column')]):
                rows.append(q(f"select '{name}' concept,'{col}' static_column,count(*) stays,count({col}) recorded from static"))
    save('static_coverage',pd.concat(rows))
    old=Path(__file__).parent/'baseline39'
    for name,key in [('label_summary','split'),('refining_waterfall',['step','effect','concept']),('variable_stats','variable')]:
        old_df=pd.read_csv(old/(name+'.csv'))
        new_df=pd.read_csv(folder/(name+'.csv'))
        save('comparison_'+name,old_df.merge(new_df,on=key,how='outer',suffixes=('_baseline39','_final41')))
    def scalar(sql):return db.execute(sql).fetchone()[0]
    checks={name:scalar('select count(*) from '+name) for name in ['events','grid','states','labels']}
    checks.update(concepts=len(cmap.concepts),duplicate_grid_keys=scalar('select count(*)-count(distinct (stay_id,timestamp)) from grid'),eligible_after_onset=scalar('select count(*) from labels where circulatory_failure_eligible and timestamp>=first_onset'),wrong_positive_window=scalar("select count(*) from labels where circulatory_failure_label=1 and (first_onset is null or first_onset<=timestamp or first_onset>timestamp+interval '8 hour')"),fully_missing_weight_stays=scalar('select count(*) from (select stay_id from grid group by 1 having bool_and(weight_imputed))'),fully_missing_weight_with_weight_based_drug=scalar('select count(*) from (select stay_id from grid group by 1 having bool_and(weight_imputed) and bool_or(greatest(norepinephrine_rate,epinephrine_rate,dopamine_rate,phenylephrine_rate,dobutamine_rate,milrinone_rate)>0))'),imputed_weight_bins=scalar('select count(*) from grid where weight_imputed'))
    assert checks['grid']==checks['labels']==checks['states']==958110
    assert not any(checks[x] for x in ['wrong_positive_window','duplicate_grid_keys','eligible_after_onset'])
    assert set(DYNAMIC)<=set(db.table('grid').columns)
    for name in ['states','labels']:
        assert not scalar(f"select count(*) from (select stay_id,timestamp from grid except all select stay_id,timestamp from {name})")
    (folder/'validation.json').write_text(json.dumps(checks,indent=2))
