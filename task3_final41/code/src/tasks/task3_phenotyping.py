"""Task 3 표현형: 순환부전 환자의 정적 K-means 클러스터링.

- 대상: Task 1 labels 의 첫 순환부전 발생(first_onset)이 있는 ICU stay
- 입력: onset 칸부터 12시간 [onset, onset + 12h) 의 생리 변수 요약 17개 + 나이 (config/phenotyping.yaml)
        · 승압제·수액·기계환기(치료 강도)와 사망·재원기간(결과)은 입력에서 뺀다 → 군집 후 비교 (Task 4 연결)
- 누수 방지: log 변환 뒤 결측 대입값·평균·표준편차·군집 중심을 train 환자로만 fit, validation/test 는 할당만
- k: k_range 마다 silhouette·최소 군집 비율·bootstrap ARI 를 계산하고 config 의 고정 규칙으로 선택
- 보고: 분할별 silhouette·비율, 유형별 임상 특성(검정 포함)·결과·치료, 안정성(bootstrap·seed·val/test 재학습),
        견고성(변수·모델·창·k 를 바꿔 다시 묶은 뒤 ARI 와 유형별 Jaccard)

입력 파일 (HSE_Task1 그대로): data/grid.parquet, data/labels.parquet, data/static.parquet, splits/patient_splits.csv
출력: {out}/results/*.csv · run_info.json, {out}/figures/*.png, {out}/data/phenotype_*.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture

from .. import viz

TREATMENT_COLUMNS = ["ne_eq", "dobutamine_rate", "milrinone_rate", "fluid_ml", "invasive_ventilation", "rrt", "antibiotic_active"]
COMORBIDITIES = ["congestive_heart_failure", "renal_disease", "severe_liver_disease", "chronic_pulmonary_disease",
                 "myocardial_infarction", "diabetes_with_complication", "dx_cardiac_arrest"]


# =============================================================================================
# 입력
# =============================================================================================
def load_task1(task1_root: Path, cfg: dict) -> dict:
    """Task 1 산출물에서 필요한 열만 읽는다. 시간 열은 datetime64 로 통일."""
    task1_root = Path(task1_root)
    cols = sorted({"stay_id", "timestamp"} | {f["column"] for f in cfg["features"].values()} | set(TREATMENT_COLUMNS))
    grid = pd.read_parquet(task1_root / "data" / "grid.parquet", columns=cols)
    labels = pd.read_parquet(task1_root / "data" / "labels.parquet", columns=["stay_id", "timestamp", "first_onset", "cf_state"])
    static = pd.read_parquet(task1_root / "data" / "static.parquet")
    splits = pd.read_csv(task1_root / "splits" / "patient_splits.csv")
    for frame, columns in [(grid, ["timestamp"]), (labels, ["timestamp", "first_onset"]), (static, ["intime", "outtime"])]:
        for c in columns:
            frame[c] = pd.to_datetime(frame[c])
    for c in grid.columns.drop(["stay_id", "timestamp"]):
        grid[c] = pd.to_numeric(grid[c], errors="coerce")
    labels["cf_state"] = pd.to_numeric(labels.cf_state, errors="coerce")
    return {"grid": grid, "labels": labels, "static": static, "splits": splits}


def onset_table(labels: pd.DataFrame) -> pd.Series:
    """stay_id → 첫 순환부전 발생 시각."""
    return labels.dropna(subset=["first_onset"]).groupby("stay_id").first_onset.first()


def window_rows(grid: pd.DataFrame, onset: pd.Series, start_h: float, end_h: float) -> pd.DataFrame:
    """onset 기준 [start_h, end_h) 시간에 끝나는 격자 칸. (0, 12) → onset 칸과 이후 11칸."""
    g = grid[grid.stay_id.isin(onset.index)].merge(onset.rename("onset"), left_on="stay_id", right_index=True)
    rel = (g.timestamp - g.onset).dt.total_seconds() / 3600
    return g[(rel >= start_h) & (rel < end_h)].assign(rel_h=rel)


def summarize(g: pd.DataFrame, features: dict) -> pd.DataFrame:
    """창 안 격자 칸을 stay별 한 줄로 요약. 값이 하나도 없으면 NaN (결측을 0으로 두지 않음)."""
    grp = g.groupby("stay_id")
    return pd.DataFrame({name: grp[f["column"]].agg(f["how"]) for name, f in features.items()})


def treatment_summary(g: pd.DataFrame) -> pd.DataFrame:
    """결과 비교용 치료 요약 (클러스터 입력 아님)."""
    g = g.assign(inotrope=(g.dobutamine_rate.fillna(0) + g.milrinone_rate.fillna(0)) > 0)
    grp = g.groupby("stay_id")
    return pd.DataFrame({
        "ne_eq_max": grp.ne_eq.max(), "vasopressor_any": grp.ne_eq.max().gt(0).astype(float),
        "inotrope_any": grp.inotrope.max().astype(float), "fluid_ml_sum": grp.fluid_ml.sum(min_count=1),
        "ventilated_frac": grp.invasive_ventilation.mean(), "rrt_any": grp.rrt.max().gt(0).astype(float),
        "antibiotic_any": grp.antibiotic_active.max().gt(0).astype(float), "window_bins": grp.size(),
    })


def cf_persistence(labels: pd.DataFrame, onset: pd.Series, hours: float) -> pd.Series:
    """onset 후 hours 시간 중 순환부전(cf_state = 1)이었던 칸 비율 (판정 가능 칸 기준). 결과 비교용."""
    lb = labels[labels.stay_id.isin(onset.index)].merge(onset.rename("onset"), left_on="stay_id", right_index=True)
    rel = (lb.timestamp - lb.onset).dt.total_seconds() / 3600
    lb = lb[(rel >= 0) & (rel < hours) & lb.cf_state.notna()]
    return lb.groupby("stay_id").cf_state.apply(lambda s: (s == 1).mean())


def build_inputs(D: dict, cfg: dict) -> dict:
    grid, labels, static, splits = D["grid"], D["labels"], D["static"], D["splits"]
    co, feats = cfg["cohort"], cfg["features"]
    onset = onset_table(labels)
    st = static.set_index("stay_id")
    rows = window_rows(grid, onset, 0, co["window_hours"])
    nbins = rows.groupby("stay_id").size()
    keep = nbins[nbins >= co["min_bins"]].index
    rows = rows[rows.stay_id.isin(keep)]
    F = summarize(rows, feats)
    for c in cfg["static_features"]:
        F[c] = pd.to_numeric(st[c].reindex(F.index), errors="coerce")
    eh = cfg["sensitivity"]["early_window_hours"]
    early = window_rows(grid, onset[onset.index.isin(keep)], -eh + 1e-6, 1e-6)   # onset 칸과 직전 (eh-1) 칸
    E = summarize(early, feats).reindex(F.index)
    for c in cfg["static_features"]:
        E[c] = F[c]
    split = st.subject_id.reindex(F.index).map(splits.set_index("subject_id").split)
    return {"F": F, "E": E, "split": split, "rows": rows, "treat": treatment_summary(rows),
            "persist": cf_persistence(labels, onset, co["window_hours"]), "onset": onset, "static": st,
            "n_onset_stays": int(len(onset)), "n_excluded_short": int(len(onset) - len(keep))}


# =============================================================================================
# 전처리 (train 으로만 fit)
# =============================================================================================
class Prep:
    """log1p(치우친 변수) → train 중앙값 대입 → train 평균·표준편차 z-score → ±clip."""

    def __init__(self, log_features: list[str], clip: float = 4.0):
        self.log_features, self.clip = list(log_features), clip

    def _log(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c in self.log_features:
            if c in X:
                X[c] = np.log1p(X[c].clip(lower=0))
        return X

    def fit(self, X: pd.DataFrame, train_idx: pd.Index) -> "Prep":
        L = self._log(X.loc[train_idx])
        self.med = L.median()
        T = L.fillna(self.med)
        self.mu, self.sd = T.mean(), T.std().replace(0, 1)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return ((self._log(X).fillna(self.med) - self.mu) / self.sd).clip(-self.clip, self.clip)


# =============================================================================================
# 군집 수 선택과 안정성
# =============================================================================================
def boot_fits(Z: np.ndarray, k: int, reps: int, rng: np.random.Generator, seed: int) -> list[np.ndarray]:
    """train 복원추출로 다시 학습한 K-means가 train 전체에 준 할당 목록."""
    out = []
    for b in range(reps):
        idx = rng.integers(0, len(Z), len(Z))
        out.append(KMeans(k, n_init=10, random_state=seed + b).fit(Z[idx]).predict(Z))
    return out


def k_table(Ztr: np.ndarray, cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """k 마다 train silhouette, inertia, 최소 군집 비율, bootstrap ARI."""
    seed, cl = cfg["seed"], cfg["clustering"]
    rows = []
    for k in range(cl["k_range"][0], cl["k_range"][1] + 1):
        km = KMeans(k, n_init=cl["n_init_select"], random_state=seed).fit(Ztr)
        share = np.bincount(km.labels_, minlength=k) / len(Ztr)
        ari = [adjusted_rand_score(km.labels_, lab) for lab in boot_fits(Ztr, k, cfg["stability"]["bootstrap_select"], rng, seed)]
        rows.append({"k": k, "silhouette_train": silhouette_score(Ztr, km.labels_), "inertia": km.inertia_, "min_cluster_share": share.min(),
                     "boot_ari_median": float(np.median(ari)), "boot_ari_p10": float(np.quantile(ari, 0.1))})
    return pd.DataFrame(rows)


def apply_k_rule(sel: pd.DataFrame, rule: dict) -> tuple[int, str, pd.Series]:
    """고정 규칙: k ≥ min_k, 최소 군집 ≥ min_cluster_share, bootstrap ARI 중앙값 ≥ min_bootstrap_ari 중 silhouette 최대.
    통과한 k가 없으면 k ≥ min_k 중 silhouette 최대 (fallback, run_info 에 기록)."""
    ok = (sel.k >= rule["min_k"]) & (sel.min_cluster_share >= rule["min_cluster_share"]) & (sel.boot_ari_median >= rule["min_bootstrap_ari"])
    pool, why = (sel[ok], "rule") if ok.any() else (sel[sel.k >= rule["min_k"]], "fallback: no k met size/stability thresholds")
    return int(pool.sort_values("silhouette_train", ascending=False).k.iloc[0]), why, ok


def best_jaccard(main: pd.Series, other: pd.Series) -> dict:
    """유형별 재현성: 주 분석의 각 유형과 가장 많이 겹치는 다른 분석 군집의 Jaccard 지수.
    ARI 는 분할 전체의 일치도라 경계가 모호한 군집 하나만 흔들려도 낮아진다 → 어떤 유형이 재현되는지 따로 본다."""
    out = {}
    for p in main.unique():
        m = set(main.index[main == p])
        out[p] = max(len(m & set(other.index[other == o])) / len(m | set(other.index[other == o])) for o in other.unique())
    return out


# =============================================================================================
# 유형 번호와 이름 (군집 중심 z값만 사용 – 결과 변수는 쓰지 않음)
# =============================================================================================
def severity_index(centers: pd.DataFrame, weights: dict) -> pd.Series:
    return sum(centers[c] * w for c, w in weights.items())


def name_phenotypes(centers: pd.DataFrame, rules: list[dict]) -> dict:
    ops = {">": np.greater, "<": np.less}
    names = {}
    for c, r in centers.iterrows():
        n = next(rule["name"] for rule in rules if all(ops[op](r[v], thr) for v, (op, thr) in rule["all"].items()))
        base, i = n, 2
        while n in names.values():
            n = f"{base} {i}"; i += 1
        names[c] = n
    return names


# =============================================================================================
# 특성 비교
# =============================================================================================
def wilson(x: pd.Series) -> tuple[float, float, float]:
    x = x.dropna(); n = len(x)
    if not n:
        return np.nan, np.nan, np.nan
    p, z = x.mean(), 1.96
    den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, c - h, c + h


def characteristics(ch: pd.DataFrame, order: list[str], features: list[str]) -> pd.DataFrame:
    """유형별 중앙값 [IQR] 또는 % 와 유형 간 차이 검정 (연속: Kruskal-Wallis, 이분: 카이제곱)."""
    cont = features + ["ne_eq_max", "fluid_ml_sum", "los_days", "hours_onset_to_icu_out"]
    binary = ["death_adm", "vasopressor_any", "inotrope_any", "rrt_any", "antibiotic_any", "ventilated_any", "cardio_icu", "emergency"] + COMORBIDITIES + ["male"]
    rows = [{"variable": "n (stays)", "type": "count", **{p: str(int((ch.phenotype == p).sum())) for p in order}}]
    for v in cont:
        r, groups = {"variable": v, "type": "median [IQR]"}, []
        for p in order:
            s = ch.loc[ch.phenotype == p, v].dropna(); groups.append(s)
            r[p] = f"{s.median():.3g} [{s.quantile(.25):.3g}–{s.quantile(.75):.3g}]" if len(s) else "NA"
        r["missing_%"] = round(ch[v].isna().mean() * 100, 1)
        r["p_value"] = stats.kruskal(*[g for g in groups if len(g)]).pvalue if sum(len(g) > 0 for g in groups) > 1 else np.nan
        rows.append(r)
    for v in binary:
        r = {"variable": v, "type": "%"}
        for p in order:
            s = ch.loc[ch.phenotype == p, v].dropna(); r[p] = f"{s.mean() * 100:.1f}" if len(s) else "NA"
        tab = pd.crosstab(ch.phenotype, ch[v])
        r["missing_%"] = round(ch[v].isna().mean() * 100, 1)
        r["p_value"] = stats.chi2_contingency(tab)[1] if tab.shape[1] == 2 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def save_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    """사람이 읽는 요약은 utf-8-sig csv (Task 1 io.save_frame 규칙과 같음)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index, encoding="utf-8-sig")


# =============================================================================================
# 그림 (영어 라벨, src/viz.py 공통 스타일)
# =============================================================================================
def fig_k_selection(sel: pd.DataFrame, k: int, rule: dict, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, col, title, thr in [(axes[0], "silhouette_train", "Silhouette (train)", None),
                                (axes[1], "boot_ari_median", "Bootstrap stability (ARI median)", rule["min_bootstrap_ari"]),
                                (axes[2], "min_cluster_share", "Smallest cluster share", rule["min_cluster_share"])]:
        ax.plot(sel.k, sel[col], color=viz.SERIES[0], marker="o", markersize=7, markeredgecolor="white", markeredgewidth=1.5)
        ax.scatter([k], sel.loc[sel.k == k, col], s=140, facecolor="none", edgecolor=viz.INK, linewidth=1.5, zorder=5)
        if thr is not None:
            ax.axhline(thr, color=viz.INK2, linestyle="--", linewidth=1)
            ax.text(sel.k.min(), thr, f"threshold {thr}", va="bottom", ha="left", fontsize=8.5, color=viz.INK2)
        ax.set_title(title); ax.set_xlabel("Number of clusters k"); ax.set_xticks(list(sel.k)); ax.grid(axis="x", visible=False)
    axes[0].annotate(f"chosen k = {k}", (k, sel.loc[sel.k == k, "silhouette_train"].iloc[0]), xytext=(10, 12), textcoords="offset points", fontsize=9)
    fig.tight_layout(); viz.save(fig, path)


def fig_heatmap(centers: pd.DataFrame, share: pd.Series, pretty: dict, path: Path):
    c = centers.T
    fig, ax = plt.subplots(figsize=(1.9 * c.shape[1] + 3.2, 7.2))
    im = ax.imshow(c.to_numpy(), cmap=viz.DIV, vmin=-1.5, vmax=1.5, aspect="auto")
    ax.set_yticks(range(len(c)), [pretty.get(i, i) for i in c.index])
    ax.set_xticks(range(c.shape[1]), [f"{p.split(' ', 1)[0]} ({share[p] * 100:.0f}%)\n{p.split(' ', 1)[1].replace(', ', ',\n')}" for p in c.columns], fontsize=9)
    for i in range(c.shape[0]):
        for j in range(c.shape[1]):
            v = c.iat[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5, color="white" if abs(v) > 1.1 else viz.INK)
    ax.grid(False); ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("Cluster center (z-score vs. train)"); cb.outline.set_visible(False)
    viz.save(fig, path)


def fig_outcomes(ch: pd.DataFrame, order: list[str], colors: dict, path: Path):
    items = [("death_adm", "In-hospital mortality"), ("vasopressor_any", "Vasopressor within 12 h"),
             ("ventilated_any", "Invasive ventilation within 12 h"), ("cf_persist_ge50", "Still in CF ≥50% of first 12 h")]
    fig, axes = plt.subplots(1, len(items), figsize=(15, 3.9), sharey=True)
    for ax, (col, title) in zip(axes, items):
        vals = [wilson(ch.loc[ch.phenotype == p, col]) for p in order]
        x = np.arange(len(order))
        ax.bar(x, [v[0] * 100 for v in vals], width=0.6, color=[colors[p] for p in order], edgecolor="white", linewidth=2)
        ax.errorbar(x, [v[0] * 100 for v in vals], yerr=[[(v[0] - v[1]) * 100 for v in vals], [(v[2] - v[0]) * 100 for v in vals]],
                    fmt="none", ecolor=viz.INK2, elinewidth=1, capsize=3)
        for xi, v in zip(x, vals):
            ax.text(xi, v[2] * 100 + 2, f"{v[0] * 100:.0f}%", ha="center", fontsize=9.5, color=viz.INK)
        ax.set_xticks(x, [p.split(" ", 1)[0] for p in order]); ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False); ax.set_ylim(0, 105)
    axes[0].set_ylabel("% of stays (95% CI)")
    fig.legend(handles=[matplotlib.patches.Patch(color=colors[p], label=p) for p in order], loc="lower center", ncol=len(order),
               bbox_to_anchor=(0.5, -0.06), fontsize=9)
    fig.tight_layout(); viz.save(fig, path)


def fig_pca(Z: pd.DataFrame, ph: pd.Series, order: list[str], colors: dict, seed: int, path: Path):
    """작은 그림 여러 개: 패널마다 한 유형만 색, 나머지 회색 (한 화면에 4색 이상을 섞지 않음)."""
    pca = PCA(2, random_state=seed).fit(Z.to_numpy()); P = pca.transform(Z.to_numpy())
    fig, axes = plt.subplots(1, len(order), figsize=(3.6 * len(order), 3.6), sharex=True, sharey=True)
    for ax, p in zip(np.atleast_1d(axes), order):
        m = (ph == p).to_numpy()
        ax.scatter(P[~m, 0], P[~m, 1], s=6, color="#d4d4d4", linewidths=0)
        ax.scatter(P[m, 0], P[m, 1], s=8, alpha=0.75, color=colors[p], edgecolors="white", linewidths=0.2)
        ax.set_title(p.replace(" ", "\n", 1), fontsize=9.5); ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.0f}%)")
    np.atleast_1d(axes)[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.0f}%)")
    fig.tight_layout(); viz.save(fig, path)


def fig_stability(boot: list[float], seed_ari: list[float], refit: dict, prop: pd.DataFrame, colors: dict, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]; rng = np.random.default_rng(0)
    for i, vals in enumerate([boot, seed_ari]):
        ax.scatter(vals, i + rng.normal(0, 0.06, len(vals)), s=22, color=viz.SERIES[0], alpha=0.7, edgecolors="white", linewidths=0.6)
        ax.text(1.02, i, f"median {np.median(vals):.2f}", va="center", fontsize=9)
    for s, v in refit.items():
        ax.scatter([v], [2], s=60, marker="D", color=viz.SERIES[1] if s == "validation" else viz.SERIES[2], edgecolors="white", linewidths=1)
    ax.text(1.02, 2, "  ".join(f"{s} {v:.2f}" for s, v in refit.items()), va="center", fontsize=9)
    ax.set_yticks([0, 1, 2], ["Bootstrap refit (train)", "Random seed, n_init=1", "Independent refit\non val / test"])
    ax.set_xlim(0, 1.0); ax.set_ylim(-0.5, 2.5); ax.set_xlabel("Adjusted Rand index vs. main model"); ax.set_title("Assignment stability")
    ax.grid(axis="y", visible=False)
    ax = axes[1]; x = np.arange(prop.shape[1]); bottom = np.zeros(prop.shape[1])
    for p in prop.index:
        vals = prop.loc[p].to_numpy() * 100
        ax.bar(x, vals, bottom=bottom, width=0.55, color=colors[p], edgecolor="white", linewidth=2, label=p)
        for xi, b, v in zip(x, bottom, vals):
            ax.text(xi, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=9, color="white")
        bottom += vals
    ax.set_xticks(x, list(prop.columns)); ax.set_ylabel("% of stays"); ax.set_title("Cluster proportions by split"); ax.grid(axis="x", visible=False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8.5)
    fig.tight_layout(); viz.save(fig, path)


def fig_robustness(jac: pd.DataFrame, ari: pd.Series, path: Path):
    fig, ax = plt.subplots(figsize=(1.6 * jac.shape[1] + 5.0, 0.62 * len(jac) + 1.4))
    im = ax.imshow(jac.to_numpy(), cmap=viz.SEQ, vmin=0, vmax=1, aspect="auto")
    for i in range(jac.shape[0]):
        for j in range(jac.shape[1]):
            v = jac.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9.5, color="white" if v > 0.6 else viz.INK)
        ax.text(jac.shape[1] - 0.35, i, f"ARI {ari.iloc[i]:.2f}", va="center", ha="left", fontsize=9, color=viz.INK2)
    ax.set_yticks(range(len(jac)), jac.index); ax.set_xticks(range(jac.shape[1]), [c.replace(" ", "\n", 1) for c in jac.columns], fontsize=8.5)
    ax.tick_params(axis="x", top=True, bottom=False, labeltop=True, labelbottom=False)
    ax.set_xlim(-0.5, jac.shape[1] + 0.6); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01); cb.set_label("Best-match Jaccard (per phenotype)"); cb.outline.set_visible(False)
    viz.save(fig, path)


# =============================================================================================
# 실행
# =============================================================================================
def run(task1_root: Path, out: Path, cfg: dict, log=print) -> dict:
    out = Path(out); rdir, fdir, ddir = out / "results", out / "figures", out / "data"
    for d in (rdir, fdir, ddir):
        d.mkdir(parents=True, exist_ok=True)
    seed, cl, rule = cfg["seed"], cfg["clustering"], cfg["clustering"]["rule"]
    pretty = {k: v["label"] for k, v in cfg["features"].items()} | cfg["static_features"]
    D = load_task1(task1_root, cfg)
    I = build_inputs(D, cfg)
    F, E, split, st = I["F"], I["E"], I["split"], I["static"]
    tr = F.index[split == "train"]
    log(f"onset stays {I['n_onset_stays']}, analysed {len(F)} (excluded <{cfg['cohort']['min_bins']} bins: {I['n_excluded_short']}); "
        f"split {split.value_counts().to_dict()}")
    miss = pd.DataFrame({"feature": F.columns, "label": [pretty[c] for c in F.columns],
                         "missing_%_all": (F.isna().mean() * 100).round(1).to_numpy(), "missing_%_train": (F.loc[tr].isna().mean() * 100).round(1).to_numpy()})
    save_csv(miss, rdir / "input_missingness.csv")

    prep = Prep(cfg["log_features"], cfg["preprocessing"]["clip_z"]).fit(F, tr)
    Z = prep.transform(F); Ztr = Z.loc[tr].to_numpy()
    rng = np.random.default_rng(seed)

    # ---- 군집 수
    sel = k_table(Ztr, cfg, rng)
    k, why, ok = apply_k_rule(sel, rule); sel["eligible"] = ok.to_numpy()
    save_csv(sel, rdir / "k_selection.csv")
    log(f"chosen k = {k} ({why})\n{sel.round(3).to_string(index=False)}")

    # ---- 최종 모델 (train fit, 전체 할당)
    km = KMeans(k, n_init=cl["n_init_final"], random_state=seed).fit(Ztr)
    raw_centers = pd.DataFrame(km.cluster_centers_, columns=Z.columns)
    order_idx = list(severity_index(raw_centers, cfg["severity_order"]).sort_values().index)
    relabel = {old: new for new, old in enumerate(order_idx)}
    cid = pd.Series([relabel[c] for c in km.predict(Z.to_numpy())], index=Z.index, name="phenotype_id")
    centers = raw_centers.loc[order_idx].reset_index(drop=True); centers.index = [f"P{i + 1}" for i in range(k)]
    names = name_phenotypes(centers, cfg["naming"])
    full = {f"P{i + 1}": f"P{i + 1} {names[f'P{i + 1}']}" for i in range(k)}
    order = [full[f"P{i + 1}"] for i in range(k)]
    ph = cid.map(lambda i: full[f"P{i + 1}"]).rename("phenotype")
    colors = {p: viz.SERIES[i] for i, p in enumerate(order)}
    centers.index = order
    save_csv(centers, rdir / "cluster_centers_z.csv", index=True)
    save_csv(F.assign(phenotype=ph).groupby("phenotype").median().loc[order].T, rdir / "phenotype_feature_medians.csv", index=True)
    (rdir / "preprocessing_train_stats.json").write_text(json.dumps({"median_after_log": prep.med.to_dict(), "mean": prep.mu.to_dict(), "std": prep.sd.to_dict(),
                                                                   "log_features": cfg["log_features"], "clip_z": prep.clip}, indent=2), encoding="utf-8")

    # ---- silhouette & 비율 (분할별)
    sil = {s: float(silhouette_score(Z.loc[split == s].to_numpy(), cid[split == s])) for s in ["train", "validation", "test"]}
    prop = pd.crosstab(ph, split, normalize="columns").loc[order, ["train", "validation", "test"]]
    counts = pd.crosstab(ph, split).loc[order, ["train", "validation", "test"]]
    counts["all"] = counts.sum(axis=1); counts["share_all"] = (counts["all"] / counts["all"].sum()).round(4)
    save_csv(counts, rdir / "cluster_sizes.csv", index=True)

    # ---- 안정성
    ref = km.predict(Ztr)
    boot_labs = boot_fits(Ztr, k, cfg["stability"]["bootstrap_final"], rng, seed)
    boot = [adjusted_rand_score(ref, lab) for lab in boot_labs]
    boot_jac = pd.DataFrame([best_jaccard(ph.loc[tr], pd.Series(lab, index=tr)) for lab in boot_labs])[order]
    save_csv(boot_jac.describe(percentiles=[.1, .5]).T, rdir / "bootstrap_jaccard_by_phenotype.csv", index=True)
    seed_ari = [adjusted_rand_score(ref, KMeans(k, n_init=1, random_state=1000 + s).fit(Ztr).labels_) for s in range(cfg["stability"]["seed_runs"])]
    refit = {}
    for s in ["validation", "test"]:
        Zs = Z.loc[split == s].to_numpy()
        refit[s] = float(adjusted_rand_score(km.predict(Zs), KMeans(k, n_init=cl["n_init_select"], random_state=seed).fit(Zs).labels_))
    save_csv(pd.DataFrame({"type": ["bootstrap"] * len(boot) + ["seed"] * len(seed_ari), "ari": boot + seed_ari}), rdir / "stability_ari.csv")

    # ---- 견고성: 같은 k (또는 k ± 1) 로 다시 묶고 ARI + 유형별 Jaccard
    sens = []
    def refit_same(X: pd.DataFrame, label: str, model: str = "kmeans", kk: int | None = None) -> np.ndarray:
        kk = kk or k
        Zc = Prep(cfg["log_features"], cfg["preprocessing"]["clip_z"]).fit(X, tr).transform(X)
        if model == "gmm":
            lab = GaussianMixture(kk, covariance_type="diag", n_init=5, random_state=seed).fit(Zc.loc[tr]).predict(Zc)
        else:
            lab = KMeans(kk, n_init=cl["n_init_select"], random_state=seed).fit(Zc.loc[tr].to_numpy()).predict(Zc.to_numpy())
        sens.append({"analysis": label, "k": kk, "ari_vs_main": adjusted_rand_score(cid, lab), "n": len(Zc),
                     **{f"jaccard::{p}": v for p, v in best_jaccard(ph, pd.Series(lab, index=X.index)).items()}})
        return lab
    sc = cfg["sensitivity"]
    hi_miss = miss.loc[miss["missing_%_train"] > sc["drop_missing_above_pct"], "feature"].tolist()
    refit_same(F.drop(columns=hi_miss), f"Drop features >{sc['drop_missing_above_pct']}% missing ({', '.join(hi_miss) or 'none'})")
    refit_same(F.drop(columns=["age"]), "Without age")
    refit_same(F, "Gaussian mixture (diag) instead of K-means", model="gmm")
    refit_same(F.drop(columns=sc["drop_correlated"]), "Drop correlated duplicates (MAP min, BUN, HCO3)")
    early_lab = refit_same(E, f"Early window: {sc['early_window_hours']} h up to onset (no post-onset data)")
    dead_all = pd.to_numeric(st.death_adm.reindex(F.index), errors="coerce")
    for dk in sc["compare_k"]:
        kk = k + dk
        if kk >= 2:
            lab = refit_same(F, f"K-means with k = {kk} (vs. chosen k = {k})", kk=kk)
            ct = pd.crosstab(ph, pd.Series(lab, index=F.index, name=f"k{kk}_cluster")).loc[order]
            ct.loc["mortality_%"] = (dead_all.groupby(lab).mean() * 100).round(1)
            ct.loc["share_%"] = (pd.Series(lab).value_counts(normalize=True).sort_index() * 100).round(1).to_numpy()
            save_csv(ct, rdir / f"crosstab_k{k}_vs_k{kk}.csv", index=True)
    sens = pd.DataFrame(sens); save_csv(sens, rdir / "sensitivity_analyses.csv")
    xt = pd.crosstab(early_lab, cid)
    early_ph = pd.Series(early_lab, index=F.index).map({e: full[f"P{xt.loc[e].idxmax() + 1}"] for e in xt.index})

    # ---- 특성·결과 비교
    ch = F.join(I["treat"].reindex(F.index))
    ch["phenotype"] = ph; ch["split"] = split
    conflict = st.death_record_conflict.reindex(F.index).astype("boolean").fillna(False).astype(bool) if "death_record_conflict" in st else False
    ch["death_adm"] = dead_all.where(~conflict)
    ch["ventilated_any"] = ch.ventilated_frac.gt(0).astype(float)
    ch["cf_persist"] = I["persist"].reindex(F.index)
    ch["cf_persist_ge50"] = ch.cf_persist.ge(0.5).astype(float).where(ch.cf_persist.notna())
    ch["los_days"] = ((st.outtime - st.intime).dt.total_seconds() / 86400).reindex(F.index)
    ch["hours_onset_to_icu_out"] = (st.outtime.reindex(F.index) - I["onset"].reindex(F.index)).dt.total_seconds() / 3600
    ch["cardio_icu"] = st.icu_type.reindex(F.index).eq("cardio").astype(float)
    ch["emergency"] = st.admission_type.reindex(F.index).eq("emergency").astype(float)
    ch["male"] = st.gender.reindex(F.index).astype(str).str.lower().isin(["m", "male"]).astype(float)
    for c in COMORBIDITIES:
        ch[c] = pd.to_numeric(st[c].reindex(F.index), errors="coerce")
    ch["icu_type"] = st.icu_type.reindex(F.index)
    save_csv(characteristics(ch, order, list(F.columns)), rdir / "phenotype_characteristics.csv")
    save_csv(pd.crosstab(ch.phenotype, ch.icu_type, normalize="index").loc[order].round(3), rdir / "icu_type_by_phenotype.csv", index=True)
    def mort_table(mask_fn):
        return pd.DataFrame([dict(zip(["mortality", "ci_low", "ci_high"], wilson(ch.loc[mask_fn(p), "death_adm"])), phenotype=p, n=int(mask_fn(p).sum())) for p in order])
    mort, mort_test, mort_early = mort_table(lambda p: ch.phenotype == p), mort_table(lambda p: (ch.phenotype == p) & (split == "test")), mort_table(lambda p: early_ph == p)
    save_csv(mort, rdir / "mortality_by_phenotype.csv"); save_csv(mort_test, rdir / "mortality_by_phenotype_test.csv"); save_csv(mort_early, rdir / "mortality_by_early_phenotype.csv")

    # ---- Task 4 등에서 쓰는 데이터
    assign = pd.DataFrame({"stay_id": F.index, "subject_id": st.subject_id.reindex(F.index).to_numpy(), "split": split.to_numpy(),
                           "onset": I["onset"].reindex(F.index).to_numpy(), "phenotype_id": cid.to_numpy() + 1, "phenotype": ph.to_numpy(),
                           "early_window_phenotype": early_ph.to_numpy()})
    save_csv(assign, ddir / "phenotype_assignments.csv")
    feats = F.add_suffix("").join(Z.add_suffix("_z")).join(ch[["death_adm", "ne_eq_max", "vasopressor_any", "fluid_ml_sum", "ventilated_frac", "rrt_any", "cf_persist"]])
    save_csv(feats.reset_index().rename(columns={"index": "stay_id"}), ddir / "phenotype_features.csv")

    # ---- 그림
    fig_k_selection(sel, k, rule, fdir / "fig1_k_selection.png")
    fig_heatmap(centers, counts.share_all, pretty, fdir / "fig2_profile_heatmap.png")
    fig_outcomes(ch, order, colors, fdir / "fig3_outcomes_treatment.png")
    fig_pca(Z, ph, order, colors, seed, fdir / "fig4_pca.png")
    fig_stability(boot, seed_ari, refit, prop, colors, fdir / "fig5_stability.png")
    jac = sens.set_index("analysis")[[f"jaccard::{p}" for p in order]]; jac.columns = order
    jac = pd.concat([pd.DataFrame([boot_jac.median()], index=[f"Bootstrap refit, median of {len(boot)}"]), jac])
    fig_robustness(jac, pd.concat([pd.Series([np.median(boot)]), sens.ari_vs_main]).reset_index(drop=True), fdir / "fig6_robustness.png")

    info = {"k": k, "k_rule": why, "n_onset_stays": I["n_onset_stays"], "n_analysed": int(len(F)), "n_excluded_short_window": I["n_excluded_short"],
            "n_by_split": split.value_counts().to_dict(), "silhouette": sil, "proportion_all": counts.share_all.to_dict(),
            "proportion_by_split": prop.round(4).to_dict(), "bootstrap_ari_median": float(np.median(boot)), "bootstrap_ari_p10": float(np.quantile(boot, .1)),
            "seed_ari_median": float(np.median(seed_ari)), "refit_ari": refit, "names": order,
            "mortality": mort.set_index("phenotype").round(4).to_dict("index"), "mortality_test": mort_test.set_index("phenotype").round(4).to_dict("index"),
            "mortality_early_window": mort_early.set_index("phenotype").round(4).to_dict("index"),
            "sensitivity_ari": sens.set_index("analysis").ari_vs_main.round(3).to_dict(), "jaccard_by_phenotype": jac.round(3).to_dict("index"),
            "high_missing_features": hi_miss, "config": {"window_hours": cfg["cohort"]["window_hours"], "min_bins": cfg["cohort"]["min_bins"], "seed": seed}}
    (rdir / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=float).replace("NaN", "null"), encoding="utf-8")
    log(json.dumps({k_: info[k_] for k_ in ["k", "silhouette", "proportion_all", "bootstrap_ari_median", "refit_ari"]}, ensure_ascii=False, default=float))
    return info
