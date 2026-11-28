"""Task 3 표현형: KMeans 정적 클러스터링 두 가지.

- run_cf(): 순환부전 환자 표현형. 첫 onset 후 12시간 생리 변수 → output/phenotyping_cf/ (report 3-1)
- run():    입실 시점 위험 분류. ICU 입실 후 첫 24시간 요약 → output/phenotyping/ (report 3-2)
- 입력: grid, labels, static, splits(subject_id, split). scaler·대입값·클러스터 중심은 train으로만 fit하고
  validation/test는 할당만 한다.

입실 24시간 표현형 설계 근거
- 입력 창 24h: 재원 중앙값이 71.5h라 72h 창은 절반 가까운 stay를 잃는다. Seymour et al. 2019 (JAMA,
  sepsis phenotypes α–δ)는 입원 초기(첫 6h) 값으로, SOFA/APACHE는 첫 24h 최악값으로 중증도를 본다.
- 변수: 활력징후 평균 + 검사 최악값(SOFA 방향) + 처치 강도. 관측이 12h 미만인 stay는 제외 (실습 minimum_observed_hours).
- 모델: KMeans (Seymour 2019와 같은 방법), train으로 scaler·중심 fit, val/test는 할당만.
- k: k ≥ 3 중 train silhouette 최대 (elbow와 임상 해석은 그림으로 확인). 안정성은 bootstrap·seed ARI.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .. import viz

SEED = 383
FEATURES = {  # (grid column, aggregation, pretty name)
    "heart_rate_mean": ("heart_rate", "mean", "Heart rate, mean"),
    "map_mean": ("map", "mean", "MAP, mean"),
    "map_min": ("map", "min", "MAP, min"),
    "resp_rate_mean": ("resp_rate", "mean", "Resp. rate, mean"),
    "spo2_min": ("spo2", "min", "SpO2, min"),
    "temperature_max": ("temperature", "max", "Temperature, max"),
    "gcs_motor_min": ("gcs_motor", "min", "GCS motor, min"),
    "lactate_max": ("lactate", "max", "Lactate, max"),
    "creatinine_max": ("creatinine", "max", "Creatinine, max"),
    "bun_max": ("bun", "max", "BUN, max"),
    "platelets_min": ("platelets", "min", "Platelets, min"),
    "bilirubin_max": ("bilirubin", "max", "Bilirubin, max"),
    "wbc_max": ("wbc", "max", "WBC, max"),
    "hemoglobin_min": ("hemoglobin", "min", "Hemoglobin, min"),
    "bicarbonate_min": ("bicarbonate", "min", "Bicarbonate, min"),
    "ph_min": ("ph", "min", "pH, min"),
    "pf_ratio_min": ("pf_ratio", "min", "PaO2/FiO2, min"),
    "ne_eq_max": ("ne_eq", "max", "NE-eq, max"),
    "fluid_ml_sum": ("fluid_ml", "sum", "IV fluid, 24h total"),
    "urine_ml_sum": ("urine_ml", "sum", "Urine, 24h total"),
    "ventilation_frac": ("invasive_ventilation", "mean", "Ventilated, fraction of hours"),
}
LOG_FEATURES = ["lactate_max", "creatinine_max", "bun_max", "bilirubin_max", "wbc_max", "ne_eq_max", "fluid_ml_sum", "urine_ml_sum"]


def _window_aggregates(g: pd.DataFrame, features: dict) -> pd.DataFrame:
    """창 안 grid 행을 stay별로 요약. sum은 값이 하나도 없으면 NaN (결측을 0으로 두지 않음)."""
    return pd.DataFrame({name: g.groupby("stay_id")[col].agg(how if how != "sum" else lambda s: s.sum(min_count=1))
                         for name, (col, how, _) in features.items()})


def first24_features(grid: pd.DataFrame, static: pd.DataFrame, hours: int = 24, min_hours: int = 12) -> pd.DataFrame:
    """입실 후 첫 hours 시간 요약 (FEATURES + 나이). 관측 칸이 min_hours 미만인 stay는 뺀다."""
    g = grid[grid.hours_in_stay <= hours]
    n = g.groupby("stay_id").size()
    keep = n[n >= min_hours].index
    g = g[g.stay_id.isin(keep)]
    f = _window_aggregates(g, FEATURES)
    f["age"] = static.set_index("stay_id").age.reindex(f.index).astype(float)
    return f


def _prep_cols(F: pd.DataFrame, train_idx: pd.Index, log_cols: list[str]) -> pd.DataFrame:
    """log1p(치우친 변수) → train median 대입 → train 평균·표준편차로 z-score → ±5 clip."""
    X = F.copy()
    for c in log_cols:
        X[c] = np.log1p(X[c].clip(lower=0))
    med = X.loc[train_idx].median(); X = X.fillna(med)
    mu, sd = X.loc[train_idx].mean(), X.loc[train_idx].std().replace(0, 1)
    return ((X - mu) / sd).clip(-5, 5)


def _split_of(F: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame) -> pd.Series:
    """stay_id(F.index) → split 이름."""
    return static.set_index("stay_id").subject_id.reindex(F.index).map(splits_frame.set_index("subject_id").split)


def _k_selection(Ztr: np.ndarray, k_range: range, rng: np.random.Generator) -> pd.DataFrame:
    """k마다 train KMeans(n_init 20)의 inertia와 silhouette(train 4,000개 표본)."""
    sil_sample = rng.choice(len(Ztr), min(4000, len(Ztr)), replace=False)
    sel = []
    for k in k_range:
        km = KMeans(k, n_init=20, random_state=SEED).fit(Ztr)
        sel.append({"k": k, "inertia": km.inertia_, "silhouette_train": silhouette_score(Ztr[sil_sample], km.labels_[sil_sample])})
    return pd.DataFrame(sel)


def _bootstrap_ari(Ztr: np.ndarray, ref: np.ndarray, k: int, rng: np.random.Generator, reps: int = 30) -> list[float]:
    """train 복원추출로 다시 fit한 KMeans의 할당과 기준 할당(ref)의 ARI."""
    out = []
    for b in range(reps):
        bi = rng.integers(0, len(Ztr), len(Ztr))
        kb = KMeans(k, n_init=10, random_state=b).fit(Ztr[bi])
        out.append(adjusted_rand_score(ref, kb.predict(Ztr)))
    return out


def run(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame, out: Path,
        k_range: range = range(2, 11), log: Callable[[str], None] = print) -> dict:
    """Task 3-2 입실 시점 위험 분류 (첫 24시간). 반환 키: k, summary, info, assign.

    출력: output/phenotyping/*.csv, run_info.json, output/figures/pheno_*.png
    """
    out = Path(out); pdir, fdir = out / "phenotyping", out / "figures"; pdir.mkdir(parents=True, exist_ok=True)
    F = first24_features(grid, static)
    split = _split_of(F, static, splits_frame)
    tr = F.index[split == "train"]
    Z = _prep_cols(F, tr, LOG_FEATURES)
    Ztr = Z.loc[tr].to_numpy()
    rng = np.random.default_rng(SEED)   # 아래 helper들이 이 rng를 순서대로 쓴다 (순서를 바꾸면 결과가 바뀐다)
    sel = _k_selection(Ztr, k_range, rng)
    sel.to_csv(pdir / "k_selection.csv", index=False)
    # k 선택 규칙: silhouette는 k=2(경증/중증 이분)에서 가장 높기 쉬워 임상적으로 덜 유용하다.
    # 그래서 k ≥ 3 중 train silhouette가 가장 높은 k를 고른다 (elbow는 그림으로만 확인). 고정 규칙이라 재현 가능.
    k_best = int(sel[sel.k >= 3].sort_values("silhouette_train", ascending=False).k.iloc[0])
    km = KMeans(k_best, n_init=50, random_state=SEED).fit(Ztr)
    # 클러스터 번호를 중증도 순서로 재정렬 (lactate max + NE-eq max 중심값 기준)
    order = np.argsort(km.cluster_centers_[:, list(Z.columns).index("lactate_max")] + km.cluster_centers_[:, list(Z.columns).index("ne_eq_max")])
    relabel = {old: new for new, old in enumerate(order)}
    assign = pd.Series([relabel[c] for c in km.predict(Z.to_numpy())], index=Z.index, name="phenotype")
    names = {i: f"P{i + 1}" for i in range(k_best)}
    sil = _silhouette_by_split(F, Z, assign, split, rng)
    sil.to_csv(pdir / "silhouette.csv", index=False)
    ch, summary, prop = _characteristics(F, assign.map(names), split, labels, static)
    summary.to_csv(pdir / "phenotype_characteristics.csv")
    prop.to_csv(pdir / "phenotype_proportions_by_split.csv")
    # ---- stability: train bootstrap ARI, seed(n_init=1) ARI
    ref = km.predict(Ztr)
    stab = [{"type": "bootstrap", "rep": b, "ari": a} for b, a in enumerate(_bootstrap_ari(Ztr, ref, k_best, rng))]
    for sd_ in range(10):
        ks = KMeans(k_best, n_init=1, random_state=1000 + sd_).fit(Ztr)
        stab.append({"type": "seed (n_init=1)", "rep": sd_, "ari": adjusted_rand_score(ref, ks.labels_)})
    stab = pd.DataFrame(stab); stab.to_csv(pdir / "stability_ari.csv", index=False)
    # 외부 일관성: test에 따로 fit한 KMeans vs train 모델 할당
    te = F.index[split == "test"]
    kt = KMeans(k_best, n_init=20, random_state=SEED).fit(Z.loc[te].to_numpy())
    ari_test = adjusted_rand_score(km.predict(Z.loc[te].to_numpy()), kt.labels_)
    centers = pd.DataFrame(km.cluster_centers_[order], columns=Z.columns, index=[names[i] for i in range(k_best)])
    centers.to_csv(pdir / "cluster_centers_z.csv")
    assign.rename("phenotype_id").to_frame().join(split.rename("split")).to_csv(pdir / "assignments.csv")
    info = {"k": k_best, "silhouette": sil.set_index("split").silhouette.to_dict(), "ari_test_refit": ari_test,
            "ari_bootstrap_median": float(stab[stab.type == "bootstrap"].ari.median()),
            "ari_seed_median": float(stab[stab.type != "bootstrap"].ari.median()), "n_stays": int(len(F)),
            "excluded_short_stays": int(grid.stay_id.nunique() - len(F))}
    # 민감도: 처치 강도(NE-eq, 수액, 환기)와 GCS(진정 영향)를 빼고 다시 묶었을 때 같은 구조인가
    phys = [c for c in Z.columns if c not in {"ne_eq_max", "fluid_ml_sum", "ventilation_frac", "gcs_motor_min"}]
    kp = KMeans(k_best, n_init=20, random_state=SEED).fit(Z.loc[tr, phys].to_numpy())
    info["ari_physiology_only_vs_main"] = float(adjusted_rand_score(km.predict(Ztr), kp.labels_))
    pd.Series(info).to_json(pdir / "run_info.json", indent=2)
    log(f"phenotyping: k={k_best}, {info}")
    fig_k_selection(sel, k_best, fdir / "pheno_k_selection.png")
    fig_heatmap(centers, summary, fdir / "pheno_center_heatmap.png")
    fig_outcomes(ch, fdir / "pheno_outcomes.png")
    fig_pca(Z, assign, names, fdir / "pheno_pca.png")
    fig_stability(stab, ari_test, fdir / "pheno_stability.png")
    return {"k": k_best, "summary": summary, "info": info, "assign": assign}


def _silhouette_by_split(F: pd.DataFrame, Z: pd.DataFrame, assign: pd.Series, split: pd.Series,
                         rng: np.random.Generator) -> pd.DataFrame:
    """split별 silhouette (각 4,000개 표본)."""
    sil_rows = []
    for s in ["train", "validation", "test"]:
        idx = F.index[split == s]
        zz = Z.loc[idx].to_numpy(); aa = assign.loc[idx].to_numpy()
        ss = rng.choice(len(zz), min(4000, len(zz)), replace=False)
        sil_rows.append({"split": s, "stays": len(idx), "silhouette": silhouette_score(zz[ss], aa[ss])})
    return pd.DataFrame(sil_rows)


def _characteristics(F: pd.DataFrame, phenotype: pd.Series, split: pd.Series, labels: pd.DataFrame,
                     static: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """표현형별 특성 (모든 split, 기술용). 반환: (stay별 표, 표현형 요약, split별 비율)."""
    st = static.set_index("stay_id")
    onset = labels.groupby("stay_id").first_onset.first()
    ch = F.copy()
    ch["phenotype"] = phenotype
    ch["split"] = split
    ch["death_adm"] = st.death_adm.reindex(F.index).astype(float).where(~st.death_record_conflict.reindex(F.index).astype(bool))
    ch["cf_any"] = onset.reindex(F.index).notna().astype(float)
    on_h = (onset.reindex(F.index) - st.intime.reindex(F.index)).dt.total_seconds() / 3600
    ch["cf_after_24h"] = ((on_h > 24)).astype(float).where(~(on_h <= 24))  # 첫 24h에 이미 CF면 제외
    ch["los_days"] = (st.outtime - st.intime).dt.total_seconds().reindex(F.index) / 86400
    ch["male"] = st.gender.reindex(F.index).eq("male").astype(float)
    ch["emergency"] = st.admission_type.reindex(F.index).eq("emergency").astype(float)
    for c in ["congestive_heart_failure", "renal_disease", "severe_liver_disease", "dx_cardiac_arrest", "dx_ischemic_stroke",
              "dx_subarachnoid_hemorrhage", "dx_intracerebral_hemorrhage"]:
        ch[c] = st[c].reindex(F.index).astype(float)
    ch["icu_type"] = st.icu_type.reindex(F.index)
    summary = ch.groupby("phenotype").agg(**{"stays": ("age", "size")},
                                          **{c: (c, "median") for c in list(FEATURES) + ["age", "los_days"]},
                                          **{f"{c}_rate": (c, "mean") for c in ["death_adm", "cf_any", "cf_after_24h", "male", "emergency",
                                                                                "congestive_heart_failure", "renal_disease", "severe_liver_disease",
                                                                                "dx_cardiac_arrest", "dx_ischemic_stroke", "dx_subarachnoid_hemorrhage",
                                                                                "dx_intracerebral_hemorrhage"]})
    summary["proportion"] = summary.stays / summary.stays.sum()
    icu = pd.crosstab(ch.phenotype, ch.icu_type, normalize="index")
    summary = summary.join(icu.add_prefix("icu_"))
    prop = pd.crosstab(ch.phenotype, ch.split, normalize="columns")
    return ch, summary, prop


def fig_k_selection(sel: pd.DataFrame, k: int, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(sel.k, sel.silhouette_train, marker="o", color=viz.SERIES[0]); axes[0].axvline(k, color=viz.SERIES[7], linestyle="--", linewidth=1)
    axes[0].set(xlabel="Number of clusters k", ylabel="Silhouette (train)", title="Silhouette score")
    axes[1].plot(sel.k, sel.inertia / 1e3, marker="o", color=viz.SERIES[0]); axes[1].axvline(k, color=viz.SERIES[7], linestyle="--", linewidth=1)
    axes[1].set(xlabel="Number of clusters k", ylabel="Within-cluster SS (×1000)", title="Elbow")
    axes[1].text(k + 0.1, axes[1].get_ylim()[1] * 0.95, f"chosen k = {k}", color=viz.SERIES[7], fontsize=9.5, va="top")
    fig.tight_layout(); return viz.save(fig, path)


def fig_heatmap(centers: pd.DataFrame, summary: pd.DataFrame, path: Path) -> Path:
    pretty = {k: v[2] for k, v in FEATURES.items()} | {"age": "Age"}
    c = centers.T
    fig, ax = plt.subplots(figsize=(1.2 * c.shape[1] + 4, 8))
    im = ax.imshow(c.to_numpy(), cmap=viz.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(c)), [pretty.get(i, i) for i in c.index])
    ax.set_xticks(range(c.shape[1]), [f"{p}\n{summary.loc[p, 'proportion'] * 100:.0f}% of stays" for p in c.columns])
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ax.text(j, i, f"{c.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8, color=viz.INK)
    ax.grid(False); ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label("Cluster center (z-score vs. train)")
    ax.set_title("Phenotype profiles: first 24 h after ICU admission", pad=40)
    return viz.save(fig, path)


def _rate_ci(x: pd.Series) -> tuple[float, float]:
    """비율과 정규근사 95% CI 반폭."""
    x = x.dropna(); p = x.mean(); n = len(x)
    se = np.sqrt(p * (1 - p) / max(n, 1))
    return p, 1.96 * se


def fig_outcomes(ch: pd.DataFrame, path: Path) -> Path:
    phen = sorted(ch.phenotype.unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col, title in [(axes[0], "death_adm", "In-hospital mortality"), (axes[1], "cf_any", "Circulatory failure during stay"),
                           (axes[2], "cf_after_24h", "New circulatory failure after 24 h")]:
        vals = [_rate_ci(ch.loc[ch.phenotype == p, col]) for p in phen]
        ax.bar(range(len(phen)), [v[0] * 100 for v in vals], yerr=[v[1] * 100 for v in vals], color=[viz.SERIES[i] for i in range(len(phen))],
               capsize=3, error_kw={"elinewidth": 1, "ecolor": viz.INK2})
        for i, v in enumerate(vals):
            ax.text(i, v[0] * 100 + v[1] * 100 + 1, f"{v[0] * 100:.0f}%", ha="center", fontsize=9)
        ax.set_xticks(range(len(phen)), phen); ax.set_title(title); ax.set_ylabel("% of stays"); ax.grid(axis="x", visible=False)
    fig.suptitle("Outcomes differ across phenotypes (95% CI)", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(); return viz.save(fig, path)


def fig_pca(Z: pd.DataFrame, assign: pd.Series, names: dict[int, str], path: Path) -> Path:
    pca = PCA(2, random_state=SEED).fit(Z.to_numpy())
    P = pca.transform(Z.to_numpy())
    rng = np.random.default_rng(0); s = rng.choice(len(P), min(5000, len(P)), replace=False)
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for i, nm in names.items():
        m = assign.to_numpy()[s] == i
        ax.scatter(P[s][m, 0], P[s][m, 1], s=6, alpha=0.5, color=viz.SERIES[i], label=nm, linewidths=0)
    ax.set(xlabel=f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}% variance)", ylabel=f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}%)",
           title="Phenotypes in principal-component space")
    ax.legend(markerscale=3); return viz.save(fig, path)


def fig_stability(stab: pd.DataFrame, ari_test: float, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, (t, g) in enumerate(stab.groupby("type")):
        ax.scatter(g.ari, np.full(len(g), i) + np.random.default_rng(i).normal(0, 0.05, len(g)), color=viz.SERIES[i], s=18)
        ax.text(1.0, i, f"median {g.ari.median():.2f}", va="center", fontsize=9, ha="right")
    ax.axvline(ari_test, color=viz.SERIES[7], linestyle="--", linewidth=1)
    ax.text(ari_test, 1.45, f" test refit ARI {ari_test:.2f}", color=viz.SERIES[7], fontsize=9)
    ax.set_yticks([0, 1], sorted(stab.type.unique())); ax.set_xlim(0, 1.02); ax.set_ylim(-0.5, 1.7)
    ax.set_xlabel("Adjusted Rand index vs. reference clustering"); ax.set_title("Cluster stability")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


# ====================================================================================
# Task 3-1. 순환부전 환자 표현형: onset 후 첫 12시간 (PDF 예시 "the first 12 hours after condition onset")
# - 코호트: 첫 onset이 있는 모든 stay (입실 때부터 CF 포함)
# - 입력: 생리 변수만. 처치 강도(승압제·수액·환기)는 넣지 않는다 → 처치 차이를 결과로 비교할 수 있게 (Task 4 연결).
#   GCS는 진정의 영향을 받아 신뢰할 수 없어 뺐다.
# ====================================================================================
CF_FEATURES = {k: v for k, v in FEATURES.items() if k not in {"ne_eq_max", "fluid_ml_sum", "ventilation_frac", "gcs_motor_min"}}
CF_LOG = [c for c in LOG_FEATURES if c in CF_FEATURES]


def cf_window_features(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, hours: int = 12,
                       min_hours: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
    """첫 onset부터 hours 시간 창 요약. 반환: (클러스터 입력 CF_FEATURES + 나이, 결과 비교용 처치 요약)."""
    onset = labels.groupby("stay_id").first_onset.first().dropna()
    g = grid[grid.stay_id.isin(onset.index)].merge(onset.rename("onset"), left_on="stay_id", right_index=True)
    g = g[(g.timestamp >= g.onset) & (g.timestamp < g.onset + pd.Timedelta(hours=hours))]
    n = g.groupby("stay_id").size()
    g = g[g.stay_id.isin(n[n >= min_hours].index)]
    f = _window_aggregates(g, CF_FEATURES)
    f["age"] = static.set_index("stay_id").age.reindex(f.index).astype(float)
    # 처치(결과 비교용, 클러스터 입력 아님)
    tr = g.groupby("stay_id").agg(ne_eq_max=("ne_eq", "max"), fluid_12h=("fluid_ml", lambda s: s.sum(min_count=1)),
                                  vent_frac=("invasive_ventilation", "mean"))
    return f, tr


def run_cf(grid: pd.DataFrame, labels: pd.DataFrame, static: pd.DataFrame, splits_frame: pd.DataFrame, out: Path,
           k_range: range = range(2, 9), log: Callable[[str], None] = print) -> dict:
    """Task 3-1 순환부전 환자 표현형 (onset 후 첫 12시간, 생리 변수만). 반환 키: k, summary, info, assign.

    assign(stay_id → 표현형 이름)은 Task 4에서 정책을 표현형별로 비교할 때 쓴다.
    출력: output/phenotyping_cf/*.csv, run_info.json, output/figures/pheno_cf_profiles.png
    """
    out = Path(out); pdir, fdir = out / "phenotyping_cf", out / "figures"; pdir.mkdir(parents=True, exist_ok=True)
    F, tr_feat = cf_window_features(grid, labels, static)
    st = static.set_index("stay_id")
    split = _split_of(F, static, splits_frame)
    tr = F.index[split == "train"]
    Z = _prep_cols(F, tr, CF_LOG)
    Ztr = Z.loc[tr].to_numpy()
    rng = np.random.default_rng(SEED)   # _k_selection → _bootstrap_ari 순서로 쓴다
    sel = _k_selection(Ztr, k_range, rng)
    sel.to_csv(pdir / "k_selection.csv", index=False)
    k_best = int(sel[sel.k >= 3].sort_values("silhouette_train", ascending=False).k.iloc[0])
    km = KMeans(k_best, n_init=50, random_state=SEED).fit(Ztr)
    # 중증도 순서(lactate max − MAP mean)로 C1, C2, ... 번호를 붙인 뒤 규칙으로 이름을 붙인다
    cols = list(Z.columns)
    sev = km.cluster_centers_[:, cols.index("lactate_max")] - km.cluster_centers_[:, cols.index("map_mean")]
    order = np.argsort(sev)
    relabel = {old: new for new, old in enumerate(order)}
    assign = pd.Series([relabel[c] for c in km.predict(Z.to_numpy())], index=Z.index, name="cf_phenotype")
    centers = pd.DataFrame(km.cluster_centers_[order], columns=cols, index=[f"C{i + 1}" for i in range(k_best)])
    names = name_cf_phenotypes(centers)
    ch = F.join(tr_feat)
    ch["phenotype"] = assign.map(lambda i: names[f"C{i + 1}"])
    ch["split"] = split
    ch["death_adm"] = st.death_adm.reindex(F.index).astype(float).where(~st.death_record_conflict.reindex(F.index).astype(bool))
    ch["icu_type"] = st.icu_type.reindex(F.index)
    for c in ["congestive_heart_failure", "renal_disease", "severe_liver_disease", "dx_cardiac_arrest"]:
        ch[c] = st[c].reindex(F.index).astype(float)
    ch["cardio_icu"] = ch.icu_type.eq("cardio").astype(float)
    summary = ch.groupby("phenotype").agg(stays=("age", "size"), **{c: (c, "median") for c in list(CF_FEATURES) + ["age"]},
                                          death_rate=("death_adm", "mean"), ne_eq_max_median=("ne_eq_max", "median"),
                                          vasopressor_any=("ne_eq_max", lambda s: (s > 0).mean()), fluid_12h_median=("fluid_12h", "median"),
                                          ventilated_frac=("vent_frac", "mean"), cardio_icu=("cardio_icu", "mean"),
                                          chf=("congestive_heart_failure", "mean"), liver=("severe_liver_disease", "mean"),
                                          cardiac_arrest=("dx_cardiac_arrest", "mean"))
    summary["proportion"] = summary.stays / summary.stays.sum()
    summary.to_csv(pdir / "phenotype_characteristics.csv")
    sil = {}
    for s_ in ["train", "validation", "test"]:
        idx = F.index[split == s_]; zz = Z.loc[idx].to_numpy(); aa = assign.loc[idx].to_numpy()
        sil[s_] = float(silhouette_score(zz, aa)) if len(set(aa)) > 1 else np.nan
    ari = _bootstrap_ari(Ztr, km.predict(Ztr), k_best, rng)
    info = {"k": k_best, "n_stays": int(len(F)), "silhouette": sil, "ari_bootstrap_median": float(np.median(ari)), "names": names}
    pd.Series(info).to_json(pdir / "run_info.json", indent=2, force_ascii=False)
    pd.DataFrame({"cf_phenotype": ch.phenotype, "split": split}).to_csv(pdir / "assignments.csv")
    centers.rename(index=names).to_csv(pdir / "cluster_centers_z.csv")
    log(f"CF phenotyping: {info}")
    fig_cf(centers.rename(index=names), summary, sel, k_best, fdir / "pheno_cf_profiles.png")
    return {"k": k_best, "summary": summary, "info": info, "assign": ch.phenotype}


def name_cf_phenotypes(centers: pd.DataFrame) -> dict[str, str]:
    """클러스터 중심(z)에서 규칙으로 이름을 붙인다 (재현 가능, 수작업 라벨 아님)."""
    names = {}
    for c, r in centers.iterrows():
        if r["lactate_max"] > 1.0 and r["ph_min"] < -0.8:
            n = "Severe metabolic shock"
        elif r["bilirubin_max"] > 1.0 and r["platelets_min"] < -0.5:
            n = "Liver–coagulopathy"
        elif r["creatinine_max"] > 0.6 and r["bun_max"] > 0.6:
            n = "Cardiorenal hypotension"
        elif r["hemoglobin_min"] < -0.7:
            n = "Anaemic / bleeding"
        elif r["map_mean"] < -0.3 and r["heart_rate_mean"] > 0.3:
            n = "Vasodilatory / tachycardic"
        elif r["lactate_max"] < 0 and r["urine_ml_sum"] > 0.3:
            n = "Mild, urine preserved"
        else:
            n = "Mild hyperlactataemia"
        base, i = n, 2
        while n in names.values():
            n = f"{base} {i}"; i += 1
        names[c] = n
    return names


def fig_cf(centers: pd.DataFrame, summary: pd.DataFrame, sel: pd.DataFrame, k: int, path: Path) -> Path:
    pretty = {k_: v[2] for k_, v in CF_FEATURES.items()} | {"age": "Age"}
    c = centers.T
    fig, axes = plt.subplots(1, 2, figsize=(16, 7.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    im = ax.imshow(c.to_numpy(), cmap=viz.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(c)), [pretty.get(i, i) for i in c.index])
    ax.set_xticks(range(c.shape[1]), [f"{p}\n{summary.loc[p, 'proportion'] * 100:.0f}%" for p in c.columns], fontsize=9)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            ax.text(j, i, f"{c.iat[i, j]:+.1f}", ha="center", va="center", fontsize=8)
    ax.grid(False); ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02).set_label("Cluster center (z-score vs. train)")
    ax.set_title("Circulatory-failure phenotypes: first 12 h after onset (physiology only)", pad=45)
    ax2 = axes[1]
    order = list(c.columns)
    s = summary.loc[order]
    y = np.arange(len(order))[::-1]
    ax2.barh(y + 0.2, s.death_rate * 100, height=0.38, color=viz.SERIES[7], label="In-hospital mortality (%)")
    ax2.barh(y - 0.2, s.vasopressor_any * 100, height=0.38, color=viz.SERIES[6], label="Received vasopressor in 12 h (%)")
    for yi, a, b in zip(y, s.death_rate * 100, s.vasopressor_any * 100):
        ax2.text(a + 1, yi + 0.2, f"{a:.0f}", va="center", fontsize=9); ax2.text(b + 1, yi - 0.2, f"{b:.0f}", va="center", fontsize=9)
    ax2.set_yticks(y, order); ax2.set_xlim(0, 105); ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2, fontsize=9); ax2.grid(axis="y", visible=False)
    ax2.set_title("Outcome and treatment by phenotype")
    fig.tight_layout()
    return viz.save(fig, path)
