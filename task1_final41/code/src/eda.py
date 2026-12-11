"""Task 1 EDA 표·그림 함수: concept 후보표, 코호트 표, 변수별 기술통계·결측률·측정 빈도, 정제 waterfall, 라벨 분포.

- 실행 순서는 tasks/task1_eda.run()이 정한다. 이 모듈은 계산과 그리기만 한다.
- 산출물은 output/eda/*.csv, output/figures/eda_*.png (그림 제목·축은 영어).
- PRETTY(변수 → 영어 표시 이름)는 Task 2 그림에서도 쓴다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from . import viz
from .preprocessing.concept_mapping import ConceptMap

NUMERIC_ORDER = ["heart_rate", "sbp", "dbp", "map", "anion_gap", "base_excess", "inr", "albumin", "capillary_refill", "resp_rate", "spo2", "temperature", "fio2",
                 "lactate", "creatinine", "bun", "platelets", "bilirubin", "wbc", "hemoglobin", "potassium",
                 "bicarbonate", "glucose", "ph", "pao2", "gcs_eye", "gcs_verbal", "gcs_motor"]
PRETTY = {"heart_rate": "Heart rate (bpm)", "sbp": "SBP (mmHg)", "dbp": "DBP (mmHg)", "map": "MAP (mmHg)",
          "cvp": "CVP (mmHg)", "resp_rate": "Resp. rate (/min)", "spo2": "SpO2 (%)", "temperature": "Temperature (°C)",
          "fio2": "FiO2 (fraction)", "lactate": "Lactate (mmol/L)", "creatinine": "Creatinine (mg/dL)",
          "bun": "BUN (mg/dL)", "platelets": "Platelets (K/uL)", "bilirubin": "Bilirubin (mg/dL)",
          "wbc": "WBC (K/uL)", "hemoglobin": "Hemoglobin (g/dL)", "potassium": "Potassium (mEq/L)",
          "bicarbonate": "Bicarbonate (mEq/L)", "glucose": "Glucose (mg/dL)", "ph": "Arterial pH",
          "pao2": "PaO2 (mmHg)", "gcs_eye": "GCS eye", "gcs_verbal": "GCS verbal", "gcs_motor": "GCS motor",
          "weight": "Weight (kg)", "ne_eq": "NE-equivalent (mcg/kg/min)", "fluid_ml": "IV fluid (mL/h)",
          "urine_ml": "Urine output (mL/h)", "pf_ratio": "PaO2/FiO2", "shock_index": "Shock index"}


def concept_candidates(cmap: ConceptMap, coverage: pd.DataFrame, refined: pd.DataFrame, d_items: pd.DataFrame) -> pd.DataFrame:
    """concept × itemid 표: 원본 행·stay 수, 정제 후 단위, p1/p50/p99, 병합 여부, 근거 (output/concept_candidates.csv)."""
    rows = []
    stats_value = refined.groupby("itemid").value.quantile([0.01, 0.5, 0.99]).unstack()
    stats_rate = refined[refined.rate.notna()].groupby("itemid").rate.quantile([0.01, 0.5, 0.99]).unstack()
    units = refined.groupby("itemid").unit.agg(lambda s: "; ".join(f"{k}:{v}" for k, v in s.astype(str).value_counts().head(3).items()))
    cov = coverage.set_index(["table", "itemid"])
    labels = d_items.set_index("itemid").label
    for name, spec in cmap.concepts.items():
        if spec["table"] == "static":
            cols = spec.get("columns", [spec.get("column")])
            rows.append({"concept": name, "table": "static", "itemid": "", "label": ", ".join(c for c in cols if c),
                         "recommendation": "use static column(s)", "evidence": spec["evidence"]})
            continue
        ids = sorted(cmap.concept_itemids(name))
        for i in ids:
            key = (spec["table"], i)
            c = cov.loc[key] if key in cov.index else None
            q = stats_rate.loc[i] if (spec["kind"] == "drug_rate" and i in stats_rate.index) else (stats_value.loc[i] if i in stats_value.index else None)
            rows.append({"concept": name, "table": spec["table"], "kind": spec["kind"], "itemid": i, "label": labels.get(i, ""),
                         "raw_rows": int(c["rows"]) if c is not None else 0, "raw_stays": int(c["stays"]) if c is not None else 0,
                         "units_after_refining": units.get(i, ""),
                         "p01": None if q is None else round(float(q[0.01]), 3), "p50": None if q is None else round(float(q[0.5]), 3),
                         "p99": None if q is None else round(float(q[0.99]), 3),
                         "recommendation": "merge" if len(ids) > 1 else "single item",
                         "evidence": spec["evidence"]})
    return pd.DataFrame(rows)


def cohort_table(static: pd.DataFrame, labels: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Table 1: 전체 stay, CF 발생 stay, CF 없는 stay의 기본 특성 (문자열로 포맷)."""
    onset = labels.groupby("stay_id").first_onset.first().notna().rename("cf_onset")
    st = static.merge(onset, left_on="stay_id", right_index=True, how="left").merge(splits, on="subject_id")
    st["los_h"] = (st.outtime - st.intime).dt.total_seconds() / 3600
    groups = {"All stays": st, "CF onset": st[st.cf_onset], "No CF onset": st[~st.cf_onset]}
    rows = []
    def add(name, fn):
        rows.append({"variable": name, **{g: fn(d) for g, d in groups.items()}})
    add("ICU stays, n", lambda d: f"{len(d):,}")
    add("Patients, n", lambda d: f"{d.subject_id.nunique():,}")
    add("Age, median [IQR]", lambda d: f"{d.age.median():.0f} [{d.age.quantile(.25):.0f}–{d.age.quantile(.75):.0f}]")
    add("Male, %", lambda d: f"{(d.gender == 'male').mean() * 100:.1f}")
    add("Emergency admission, %", lambda d: f"{d.admission_type.str.lower().eq('emergency').mean() * 100:.1f}")
    for t in st.icu_type.value_counts().index:
        add(f"ICU type: {t}, %", lambda d, t=t: f"{d.icu_type.eq(t).mean() * 100:.1f}")
    for c in ["congestive_heart_failure", "renal_disease", "chronic_pulmonary_disease", "diabetes_with_complication", "severe_liver_disease"]:
        add(f"{c.replace('_', ' ').capitalize()}, %", lambda d, c=c: f"{d[c].astype(float).mean() * 100:.1f}")
    add("ICU LOS hours, median [IQR]", lambda d: f"{d.los_h.median():.0f} [{d.los_h.quantile(.25):.0f}–{d.los_h.quantile(.75):.0f}]")
    add("In-hospital death (death_adm), %", lambda d: f"{d.death_adm.astype(float).mean() * 100:.1f}")
    return pd.DataFrame(rows)


def variable_stats(refined: pd.DataFrame, grid: pd.DataFrame, intervals: pd.DataFrame) -> pd.DataFrame:
    """변수별 기술통계, stay 커버리지, 시간 칸 결측률(ffill 전·후), 측정 간격. 처치 변수는 값 > 0인 칸 기준."""
    meas = refined[(refined.record_kind == "measurement") & refined.value.notna()]
    rows = []
    n_stays = grid.stay_id.nunique()
    stay_days = grid.groupby("stay_id").hours_in_stay.max().sum() / 24
    for f in NUMERIC_ORDER:
        if f not in grid:
            continue
        v = meas.loc[meas.feature.astype(str) == f, "value"]
        obs = grid[f"{f}_observed"]
        stays_with = grid.loc[obs, "stay_id"].nunique()
        concept = "gcs" if f.startswith("gcs_") else f
        iv = intervals.set_index("concept").reindex([concept]).iloc[0]
        rows.append({"variable": f, "records": len(v), "mean": v.mean(), "std": v.std(), "min": v.min(),
                     "q25": v.quantile(.25), "median": v.median(), "q75": v.quantile(.75), "max": v.max(),
                     "stays_with_any_pct": 100 * stays_with / n_stays,
                     "hours_missing_raw_pct": 100 * (1 - obs.mean()),
                     "hours_missing_after_ffill_pct": 100 * grid[f].isna().mean(),
                     "records_per_stay_day": len(v) / stay_days,
                     "interval_median_h": iv.median_h, "interval_p75_h": iv.p75_h})
    for f in ["ne_eq", "fluid_ml", "urine_ml", "antibiotic_active", "invasive_ventilation", "rrt", "blood_culture_recent"]:
        x = grid[f]
        pos = x > 0
        rows.append({"variable": f, "records": int(pos.sum()), "mean": x[pos].mean(), "std": x[pos].std(),
                     "min": x[pos].min(), "q25": x[pos].quantile(.25), "median": x[pos].median(), "q75": x[pos].quantile(.75),
                     "max": x[pos].max(), "stays_with_any_pct": 100 * grid.loc[pos, "stay_id"].nunique() / n_stays,
                     "hours_missing_raw_pct": 100 * x.isna().mean(), "hours_missing_after_ffill_pct": 100 * x.isna().mean()})
    return pd.DataFrame(rows).round(3)


# ---------------------------------------------------------------- figures
def fig_distributions(refined: pd.DataFrame, path: Path) -> Path:
    meas = refined[(refined.record_kind == "measurement") & refined.value.notna()]
    feats = [f for f in NUMERIC_ORDER if not f.startswith("gcs")][:20]
    fig, axes = plt.subplots(4, 5, figsize=(15, 10.5))
    for ax, f in zip(axes.flat, feats):
        v = meas.loc[meas.feature.astype(str) == f, "value"]
        lo, hi = v.quantile([0.005, 0.995])
        ax.hist(v.clip(lo, hi), bins=50, color=viz.SERIES[0], edgecolor=viz.SURFACE, linewidth=0.3)
        ax.set_title(PRETTY.get(f, f), fontsize=10.5)
        ax.text(0.98, 0.95, f"median {v.median():.3g}\nn={len(v):,}", transform=ax.transAxes, ha="right", va="top",
                fontsize=8.5, color=viz.INK2)
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("Distribution of cleaned measurements (0.5–99.5th percentile shown)", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_missingness(stats: pd.DataFrame, path: Path) -> Path:
    s = stats[stats.variable.isin(NUMERIC_ORDER)].sort_values("hours_missing_raw_pct")
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    y = np.arange(len(s))
    ax.barh(y - 0.2, s.hours_missing_raw_pct, height=0.38, color=viz.SERIES[0], label="No measurement in hour")
    ax.barh(y + 0.2, s.hours_missing_after_ffill_pct, height=0.38, color=viz.SERIES[1], label="Still missing after forward fill")
    ax.set_yticks(y, [PRETTY.get(v, v) for v in s.variable])
    ax.set_xlabel("Hours missing (%)")
    ax.set_xlim(0, 100)
    ax.legend(loc="lower right")
    ax.set_title("Missingness on the 1-hour grid")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_intervals(intervals: pd.DataFrame, path: Path) -> Path:
    iv = intervals[intervals.concept != "weight"].sort_values("median_h")
    fig, ax = plt.subplots(figsize=(8, 6.5))
    y = np.arange(len(iv))
    ax.hlines(y, iv.median_h, iv.p90_h, color=viz.SERIES[0], alpha=0.35, linewidth=4)
    ax.plot(iv.median_h, y, "o", color=viz.SERIES[0], markersize=7, label="Median")
    ax.plot(iv.p90_h, y, "|", color=viz.SERIES[0], markersize=12, markeredgewidth=2, label="90th percentile")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8, 12, 24, 48], ["1h", "2h", "4h", "8h", "12h", "24h", "48h"])
    ax.set_yticks(y, [PRETTY.get(c, c.upper() if c == "gcs" else c) for c in iv.concept])
    ax.set_xlabel("Time between consecutive measurements (log scale)")
    ax.set_title("Measurement frequency: vitals hourly, labs about twice a day")
    ax.legend(loc="lower right")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_waterfall(waterfall: pd.DataFrame, path: Path) -> Path:
    w = waterfall.copy()
    w["group"] = w.step.str.replace(r"^6_outlier_.*", "6_outlier (all concepts)", regex=True)
    g = w.groupby(["group", "effect"]).n.sum().reset_index()
    g = g[~g.group.isin(["0_extracted", "9_final"])].sort_values("group")
    names = {"1_no_icu_stay": "No ICU stay id", "2_unknown_time_or_order": "Unknown time / order only",
             "3a_reversed_interval": "Reversed interval", "3b_outside_admission": "Outside admission",
             "3c_outside_icu_stay_window": "Outside ICU stay", "4a_redacted_value": "Redacted value ('___')",
             "4b_unparseable_value": "Non-numeric value", "6_outlier (all concepts)": "Physiological outlier",
             "7a_negative_amount": "Negative amount", "7b_input_rate_outlier": "Infusion rate outlier",
             "8a_exact_duplicate": "Exact duplicate", "8b_sbp_below_dbp": "SBP < DBP",
             "8c_map_outside_dbp_sbp": "MAP outside [DBP, SBP]", "9a_no_value_left": "No value left"}
    fig, ax = plt.subplots(figsize=(9, 6))
    y = np.arange(len(g))
    colors = [viz.SERIES[7] if e == "rows_dropped" else viz.SERIES[3] for e in g.effect]
    ax.barh(y, g.n, color=colors)
    for yi, n in zip(y, g.n):
        ax.text(n * 1.08, yi, f"{n:,}", va="center", fontsize=9, color=viz.INK2)
    ax.set_xscale("log")
    ax.set_yticks(y, [names.get(s, s) for s in g.group])
    ax.invert_yaxis()
    start = int(waterfall.loc[waterfall.step == "0_extracted", "n"].sum())
    end = int(waterfall.loc[waterfall.step == "9_final", "n"].sum())
    ax.set_title(f"Data cleaning: {start:,} → {end:,} records")
    ax.set_xlabel("Records affected (log scale)")
    ax.legend(handles=[Patch(color=viz.SERIES[7], label="Row removed"), Patch(color=viz.SERIES[3], label="Value set to missing")],
              loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_cohort(static: pd.DataFrame, path: Path) -> Path:
    st = static.copy()
    st["los_d"] = (st.outtime - st.intime).dt.total_seconds() / 86400
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    axes[0].hist(st.age, bins=30, color=viz.SERIES[0], edgecolor=viz.SURFACE)
    axes[0].set_title("Age"); axes[0].set_xlabel("Years")
    vc = st.icu_type.value_counts()
    axes[1].barh(vc.index[::-1], vc.values[::-1], color=viz.SERIES[0])
    axes[1].set_title("ICU type"); axes[1].set_xlabel("ICU stays"); axes[1].grid(axis="y", visible=False)
    axes[2].hist(st.los_d.clip(upper=30), bins=40, color=viz.SERIES[0], edgecolor=viz.SURFACE)
    axes[2].set_title("ICU length of stay (capped at 30 days)"); axes[2].set_xlabel("Days")
    fig.suptitle(f"Cohort: {st.subject_id.nunique():,} patients, {len(st):,} ICU stays", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_labels(labels: pd.DataFrame, static: pd.DataFrame, summary: pd.DataFrame, path: Path) -> Path:
    onset = labels.groupby("stay_id").first_onset.first().dropna()
    intime = static.set_index("stay_id").intime.reindex(onset.index)
    h = (onset - intime).dt.total_seconds() / 3600
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), gridspec_kw={"width_ratios": [1.4, 1, 1]})
    axes[0].hist(h.clip(upper=168), bins=np.arange(0, 170, 4), color=viz.SERIES[7], edgecolor=viz.SURFACE)
    axes[0].axvline(h.median(), color=viz.INK, linewidth=1.2, linestyle="--")
    axes[0].text(h.median() + 3, axes[0].get_ylim()[1] * 0.9, f"median {h.median():.0f} h", fontsize=9.5)
    axes[0].set_title("Time of first circulatory failure onset"); axes[0].set_xlabel("Hours after ICU admission (capped at 7 days)")
    axes[0].set_ylabel("ICU stays")
    rr = labels.label_reason.value_counts()
    order = ["negative", "positive", "after_onset", "unknown_state", "incomplete_followup", "prevalent_at_admission"]
    rr = rr.reindex([o for o in order if o in rr.index])
    cols = [viz.SERIES[0], viz.SERIES[7], viz.MUTED, viz.SERIES[3], viz.SERIES[4], viz.SERIES[6]]
    axes[1].barh(range(len(rr)), rr.values, color=cols[:len(rr)])
    axes[1].set_yticks(range(len(rr)), [r.replace("_", " ") for r in rr.index]); axes[1].invert_yaxis()
    axes[1].set_xscale("log"); axes[1].set_title("Grid hours by label status"); axes[1].set_xlabel("Hours (log scale)")
    axes[1].grid(axis="y", visible=False)
    s = summary[summary.split != "all"].set_index("split").reindex(["train", "validation", "test"])
    x = np.arange(3)
    axes[2].bar(x, s.positive_fraction_rows * 100, width=0.55, color=viz.SERIES[7])
    for xi, a, b, n in zip(x, s.positive_fraction_rows * 100, s.stay_onset_fraction * 100, s.positive_rows):
        axes[2].text(xi, a + 0.03, f"{a:.2f}%\n({n:,} pos.)", ha="center", fontsize=9)
        axes[2].text(xi, 0.08, f"stays with\nonset {b:.1f}%", ha="center", fontsize=8.5, color="white")
    axes[2].set_xticks(x, ["Train", "Validation", "Test"])
    axes[2].set_title("Positive time points by split"); axes[2].set_ylabel("% of eligible hours")
    axes[2].set_ylim(0, 2.0); axes[2].grid(axis="x", visible=False)
    fig.tight_layout()
    return viz.save(fig, path)
