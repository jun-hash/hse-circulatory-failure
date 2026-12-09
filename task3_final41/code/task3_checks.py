"""Task 3 결과 독립 검증: 저장된 산출물을 Task 1 원자료와 다시 대조해 results/validation.json 을 쓴다.

python task3_checks.py /path/to/HSE_Task1 /path/to/result
"""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT = Path(__file__).resolve().parent


def check(task1_root: Path, out: Path) -> dict:
    cfg = yaml.safe_load((ROOT / "config" / "phenotyping.yaml").read_text(encoding="utf-8"))
    R, Dd = out / "results", out / "data"
    info = json.loads((R / "run_info.json").read_text(encoding="utf-8"))
    a = pd.read_csv(Dd / "phenotype_assignments.csv")
    f = pd.read_csv(Dd / "phenotype_features.csv").set_index("stay_id")
    sel = pd.read_csv(R / "k_selection.csv")
    splits = pd.read_csv(task1_root / "splits" / "patient_splits.csv")
    labels = pd.read_parquet(task1_root / "data" / "labels.parquet", columns=["stay_id", "timestamp", "first_onset"])
    static = pd.read_parquet(task1_root / "data" / "static.parquet", columns=["stay_id", "death_adm", "death_record_conflict"])
    labels["timestamp"] = pd.to_datetime(labels.timestamp); labels["first_onset"] = pd.to_datetime(labels.first_onset)
    v, k = {}, info["k"]

    # 1. 배정: stay 당 한 번, 번호 범위
    v["assigned_stays"] = int(len(a)); v["duplicate_stays"] = int(a.stay_id.duplicated().sum())
    v["phenotype_id_out_of_range"] = int((~a.phenotype_id.between(1, k)).sum())
    # 2. 분할: Task 1 환자 분할과 일치, 환자가 두 분할에 걸치지 않음
    m = a.merge(splits, on="subject_id", suffixes=("", "_task1"))
    v["split_mismatch"] = int((m.split != m.split_task1).sum())
    v["subjects_in_multiple_splits"] = int(a.groupby("subject_id").split.nunique().gt(1).sum())
    # 3. 코호트: onset 후 창의 칸 수를 labels 로 다시 세서 분석 대상과 같은지
    on = labels.dropna(subset=["first_onset"]).groupby("stay_id").first_onset.first()
    lb = labels[labels.stay_id.isin(on.index)].merge(on.rename("on"), left_on="stay_id", right_index=True)
    rel = (lb.timestamp - lb.on).dt.total_seconds() / 3600
    nb = lb[(rel >= 0) & (rel < cfg["cohort"]["window_hours"])].groupby("stay_id").size()
    eligible = set(nb[nb >= cfg["cohort"]["min_bins"]].index)
    v["cohort_recount_matches"] = eligible == set(a.stay_id)
    v["onset_stays"] = int(len(on)); v["excluded_short_window"] = int(len(on) - len(eligible))
    # 4. 누수: 저장된 대입값·평균이 train 만으로 계산한 값과 같고, 전체로 계산한 값과는 다른지
    stats_ = json.loads((R / "preprocessing_train_stats.json").read_text(encoding="utf-8"))
    raw_cols = list(cfg["features"]) + list(cfg["static_features"])
    X = f[raw_cols].copy()
    for c in cfg["log_features"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    tr = a.set_index("stay_id").split.reindex(X.index) == "train"
    med_tr, med_all = X[tr].median(), X.median()
    saved = pd.Series(stats_["median_after_log"])[raw_cols]
    v["train_median_matches_saved"] = bool(np.allclose(saved, med_tr, equal_nan=True))
    v["features_where_all_data_median_differs"] = int((~np.isclose(med_all, med_tr)).sum())
    # 5. 재현성: 저장된 z값으로 train 에서 다시 학습하면 같은 배정이 나오는지
    Z = f[[c + "_z" for c in raw_cols]].to_numpy()
    km = KMeans(k, n_init=cfg["clustering"]["n_init_final"], random_state=cfg["seed"]).fit(Z[tr.to_numpy()])
    v["refit_ari_vs_saved"] = float(adjusted_rand_score(a.set_index("stay_id").phenotype_id.reindex(f.index), km.predict(Z)))
    # 6. k 규칙
    r = cfg["clustering"]["rule"]
    ok = sel[(sel.k >= r["min_k"]) & (sel.min_cluster_share >= r["min_cluster_share"]) & (sel.boot_ari_median >= r["min_bootstrap_ari"])]
    v["chosen_k_follows_rule"] = bool(len(ok) and int(ok.sort_values("silhouette_train").k.iloc[-1]) == k)
    # 7. silhouette·비율 재계산
    ids = a.set_index("stay_id").phenotype_id.reindex(f.index)
    sp = a.set_index("stay_id").split.reindex(f.index)
    v["silhouette_recomputed"] = {s: round(float(silhouette_score(Z[(sp == s).to_numpy()], ids[sp == s])), 4) for s in ["train", "validation", "test"]}
    v["silhouette_matches_run_info"] = all(abs(v["silhouette_recomputed"][s] - info["silhouette"][s]) < 1e-3 for s in v["silhouette_recomputed"])
    v["proportions_sum_to_one"] = bool(abs(sum(info["proportion_all"].values()) - 1) < 1e-3)
    # 8. 사망률 재계산 (static 원자료)
    d = a.merge(static, on="stay_id")
    conflict = d.death_record_conflict.astype("boolean").fillna(False).astype(bool)   # 사망 기록이 서로 모순되는 입실은 사망률에서 제외 (분석과 같은 규칙)
    v["death_record_conflict_excluded"] = int(conflict.sum())
    rec = pd.to_numeric(d.death_adm, errors="coerce").where(~conflict).groupby(d.phenotype).mean()
    v["mortality_recomputed"] = rec.round(4).to_dict()
    v["mortality_matches_run_info"] = all(abs(rec[p] - info["mortality"][p]["mortality"]) < 0.005 for p in info["names"])
    # 9. 입력에 치료·결과 변수 없음
    banned = {"ne_eq", "fluid_ml", "invasive_ventilation", "death_adm", "rrt", "antibiotic_active"}
    v["no_treatment_or_outcome_inputs"] = not banned & {x["column"] for x in cfg["features"].values()}
    v["all_passed"] = bool(v["duplicate_stays"] == 0 and v["phenotype_id_out_of_range"] == 0 and v["split_mismatch"] == 0 and v["subjects_in_multiple_splits"] == 0
                           and v["cohort_recount_matches"] and v["train_median_matches_saved"] and v["refit_ari_vs_saved"] > 0.999
                           and v["chosen_k_follows_rule"] and v["silhouette_matches_run_info"] and v["proportions_sum_to_one"]
                           and v["mortality_matches_run_info"] and v["no_treatment_or_outcome_inputs"])
    (R / "validation.json").write_text(json.dumps(v, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    return v


if __name__ == "__main__":
    print(json.dumps(check(*map(Path, sys.argv[1:3])), indent=2, ensure_ascii=False, default=float))
