"""Task 1: concept 후보표, 코호트 표, 변수 통계, 측정 간격, 정제 waterfall, 라벨 분포 그림."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import eda, io


def measurement_intervals(refined: pd.DataFrame) -> pd.DataFrame:
    e = refined[(refined.record_kind == "measurement") & refined.value.notna()][["stay_id", "concept", "event_time"]]
    rows = []
    for c, g in e.groupby("concept", observed=True):
        g = g.sort_values(["stay_id", "event_time"])
        d = g.groupby("stay_id").event_time.diff().dt.total_seconds() / 3600
        d = d[d > 0]
        rows.append(dict(concept=c, n=len(g), median_h=d.median(), p75_h=d.quantile(.75), p90_h=d.quantile(.9)))
    return pd.DataFrame(rows).round(2)


def run(tables, cmap, refined, grid, labels, splits_frame, out: Path, coverage: pd.DataFrame | None = None) -> dict:
    out = Path(out)
    intervals = measurement_intervals(refined); io.save_frame(intervals, out / "eda/measurement_intervals.csv")
    if coverage is not None:
        io.save_frame(eda.concept_candidates(cmap, coverage, refined, tables["d_items"]), out / "concept_candidates.csv")
    t1 = eda.cohort_table(tables["static"], labels, splits_frame); io.save_frame(t1, out / "eda/cohort_table.csv")
    vs = eda.variable_stats(refined, grid, intervals); io.save_frame(vs, out / "eda/variable_stats.csv")
    wf = pd.read_csv(out / "eda/refining_waterfall.csv"); summary = pd.read_csv(out / "eda/label_summary.csv")
    figs = [eda.fig_distributions(refined, out / "figures/eda_distributions.png"), eda.fig_missingness(vs, out / "figures/eda_missingness.png"),
            eda.fig_intervals(intervals, out / "figures/eda_measurement_intervals.png"), eda.fig_waterfall(wf, out / "figures/eda_refining_waterfall.png"),
            eda.fig_cohort(tables["static"], out / "figures/eda_cohort.png"),
            eda.fig_labels(labels, tables["static"], summary, out / "figures/label_onset_and_prevalence.png")]
    return {"cohort": t1, "variable_stats": vs, "intervals": intervals, "figures": figs}
