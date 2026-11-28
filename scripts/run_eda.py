"""Task 1 EDA만 다시 그리기 (캐시된 events·grid·labels 사용). notebook의 task1_eda.run()과 같은 산출물.

실행: 레포 루트에서 `uv run python scripts/run_eda.py`
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import pandas as pd
from src import io, eda
from src.pipeline import load_cmap, ROOT
from src.preprocessing.splits import make_splits
T = io.load_tables(ROOT/"dataset"); cmap = load_cmap(T, ROOT/"dataset")
refined = pd.read_parquet(ROOT/"output/cache/events_refined.parquet")
grid = pd.read_parquet(ROOT/"output/cache/grid.parquet"); labels = pd.read_parquet(ROOT/"output/cache/labels.parquet")
cov = pd.read_parquet(ROOT/"output/cache/item_coverage.parquet")
splits = make_splits(T["static"], 383, (0.7,0.15,0.15), ROOT/"output/splits/patient_splits.csv").to_frame()
intervals = pd.read_csv(ROOT/"output/eda/measurement_intervals.csv")
wf = pd.read_csv(ROOT/"output/eda/refining_waterfall.csv"); summary = pd.read_csv(ROOT/"output/eda/label_summary.csv")
out = ROOT/"output"
cc = eda.concept_candidates(cmap, cov, refined, T["d_items"]); io.save_frame(cc, out/"concept_candidates.csv")
t1 = eda.cohort_table(T["static"], labels, splits); io.save_frame(t1, out/"eda/cohort_table.csv"); print(t1.to_string())
vs = eda.variable_stats(refined, grid, intervals); io.save_frame(vs, out/"eda/variable_stats.csv")
print(vs[["variable","records","median","stays_with_any_pct","hours_missing_raw_pct","hours_missing_after_ffill_pct"]].to_string())
for f in [eda.fig_distributions(refined, out/"figures/eda_distributions.png"), eda.fig_missingness(vs, out/"figures/eda_missingness.png"),
          eda.fig_intervals(intervals, out/"figures/eda_measurement_intervals.png"), eda.fig_waterfall(wf, out/"figures/eda_refining_waterfall.png"),
          eda.fig_cohort(T["static"], out/"figures/eda_cohort.png"), eda.fig_labels(labels, T["static"], summary, out/"figures/label_onset_and_prevalence.png")]:
    print(f)
