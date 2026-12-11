"""Task 2 예측 실행: 5개 모델 학습 → test 평가(CI) → alarm · calibration · subgroup · 해석 → 표와 그림.

- 입력: output/cache/{grid,labels,states}.parquet, dataset/static.parquet, output/splits/patient_splits.csv
- 학습 (lightgbm과 torch는 libomp 충돌 때문에 별도 프로세스):
  - fit_tabular(): LR · LightGBM · lactate 제외 LightGBM → output/cache/pred_tabular.parquet, SHAP, 계수
  - fit_neural():  LSTM · GRU-D · Transformer → output/cache/pred_neural.parquet, 학습 기록
- 평가 run(): output/prediction/*.csv, output/figures/pred_*.png
- 임계값·보정기는 validation, 지표는 test. CI는 환자 단위 bootstrap.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, roc_curve

from .. import viz
from ..modeling import evaluation as ev
from ..modeling.inputs import PredictionData, prepare_prediction_inputs

Log = Callable[[str], None]
MODELS = ["logistic", "lightgbm", "lstm", "grud", "transformer"]


def _load(out: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """grid, labels, static, splits를 캐시·데이터 폴더에서 읽는다."""
    grid = pd.read_parquet(out / "cache/grid.parquet")
    labels = pd.read_parquet(out / "cache/labels.parquet")
    static = pd.read_parquet(out.parent / "dataset/static.parquet")
    splits = pd.read_csv(out / "splits/patient_splits.csv")
    return grid, labels, static, splits


def fit_tabular(out: Path, log: Log = print) -> None:
    """프로세스 A (torch 없음): LR · LightGBM 학습, SHAP 계산, 예측 저장."""
    from ..modeling.tabular import LightGBMModel, LogisticModel
    out = Path(out); pdir = out / "prediction"; pdir.mkdir(parents=True, exist_ok=True); (out / "models").mkdir(parents=True, exist_ok=True)
    grid, labels, static, splits = _load(out)
    data = prepare_prediction_inputs(grid, labels, static, splits)
    tr, va, te = data.idx("train"), data.idx("validation"), data.idx("test")
    y, X = data.meta.label.to_numpy(), data.X_tab
    t0 = time.time()
    lr = LogisticModel().fit(X.iloc[tr], y[tr], X.iloc[va], y[va])
    log(f"logistic C={lr.C} search={lr.search} ({time.time() - t0:.0f}s)")
    gbm = LightGBMModel().fit(X.iloc[tr], y[tr], X.iloc[va], y[va])
    gbm.model.save_model(str(out / "models/lightgbm.txt"))
    log(f"lightgbm best_iter={gbm.model.best_iteration} ({time.time() - t0:.0f}s)")
    # 절제 실험: lactate 관련 feature를 모두 뺀 LightGBM. AUROC가 크게 떨어지면 성능이 "lactate 상태 인식"에서 온다는 뜻
    no_lac = [c for c in X.columns if not c.startswith("lactate__")]
    gbm_nl = LightGBMModel().fit(X.iloc[tr][no_lac], y[tr], X.iloc[va][no_lac], y[va])
    log(f"lightgbm without lactate features: best_iter={gbm_nl.model.best_iteration}")
    pred = data.meta[["subject_id", "stay_id", "timestamp", "split", "label"]].assign(logistic=lr.predict(X), lightgbm=gbm.predict(X),
                                                                                       lightgbm_no_lactate=gbm_nl.predict(X[no_lac]))
    pred.to_parquet(out / "cache/pred_tabular.parquet", index=False)
    lr.coefficients().to_csv(pdir / "logistic_coefficients.csv", index=False)
    pd.DataFrame(lr.search).to_csv(pdir / "logistic_C_search.csv", index=False)
    shap = gbm.shap(X.iloc[te])
    shap_df = pd.DataFrame(shap[:, :-1].astype(np.float32), columns=X.columns)
    shap_df.to_parquet(out / "cache/shap_test.parquet", index=False)
    X.iloc[te].reset_index(drop=True).astype(np.float32).to_parquet(out / "cache/X_test.parquet", index=False)
    imp = shap_df.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
    imp.to_csv(pdir / "lightgbm_shap_importance.csv", index=False)
    gain = pd.Series(gbm.model.feature_importance("gain"), index=X.columns).sort_values(ascending=False)
    gain.rename("gain").to_csv(pdir / "lightgbm_gain_importance.csv")
    json.dump({"logistic_C": lr.C, "lightgbm_best_iteration": gbm.model.best_iteration}, open(pdir / "tabular_info.json", "w"))


def fit_neural(out: Path, log: Log = print) -> None:
    """프로세스 B (lightgbm 없음): LSTM · GRU-D · Transformer."""
    from ..modeling.neural import NeuralModel
    out = Path(out); pdir = out / "prediction"
    grid, labels, static, splits = _load(out)
    data = prepare_prediction_inputs(grid, labels, static, splits)
    tr, va = data.idx("train"), data.idx("validation")
    pred = data.meta[["subject_id", "stay_id", "timestamp", "split", "label"]].copy()
    hist = []
    for kind in ["lstm", "grud", "transformer"]:
        t0 = time.time()
        nm = NeuralModel(kind, max_epochs=15, patience=3).fit(data, tr, va, log=log)
        nm.save(out / "models" / f"{kind}.pt")
        pred[kind] = nm.predict_idx(np.arange(len(pred)))
        hist += [{"model": kind, **h} for h in nm.history]
        log(f"{kind} done ({time.time() - t0:.0f}s)")
    pred.to_parquet(out / "cache/pred_neural.parquet", index=False)
    pd.DataFrame(hist).to_csv(pdir / "dl_training_history.csv", index=False)


def _subprocess(fn: str, out: Path, log: Log) -> None:
    """fit_tabular / fit_neural을 새 파이썬 프로세스에서 실행하고 stdout을 log로 넘긴다 (libomp 충돌 회피)."""
    root = Path(__file__).resolve().parents[2]
    code = f"from src.tasks.task2_prediction import {fn}; {fn}(__import__('pathlib').Path({str(Path(out).resolve())!r}))"
    proc = subprocess.run([sys.executable, "-u", "-c", code], cwd=root, capture_output=True, text=True)
    for line in proc.stdout.splitlines():
        log(line)
    if proc.returncode != 0:
        raise RuntimeError(f"{fn} failed:\n{proc.stderr[-3000:]}")


def run(out: Path, n_boot: int = 1000, refit: bool = True, log: Log = print) -> dict:
    """Task 2 전체. refit=False면 저장된 예측(output/cache/pred_*.parquet)을 읽어 평가만 한다.

    반환 키: metrics, metrics_after_12h, metrics_by_state, alarms, calibration, subgroups, best
    """
    out = Path(out); pdir = out / "prediction"
    if refit or not (out / "cache/pred_tabular.parquet").exists():
        _subprocess("fit_tabular", out, log)
    if refit or not (out / "cache/pred_neural.parquet").exists():
        _subprocess("fit_neural", out, log)
    t0 = time.time()
    grid, labels, static, splits = _load(out)
    data = prepare_prediction_inputs(grid, labels, static, splits)
    pt, pn = pd.read_parquet(out / "cache/pred_tabular.parquet"), pd.read_parquet(out / "cache/pred_neural.parquet")
    assert (pt.stay_id.to_numpy() == data.meta.stay_id.to_numpy()).all() and (pn.stay_id.to_numpy() == data.meta.stay_id.to_numpy()).all()
    preds = {"logistic": pt.logistic.to_numpy(), "lightgbm": pt.lightgbm.to_numpy(),
             "lstm": pn.lstm.to_numpy(), "grud": pn.grud.to_numpy(), "transformer": pn.transformer.to_numpy()}
    va, te = data.idx("validation"), data.idx("test")
    y = data.meta.label.to_numpy()
    groups = data.meta.subject_id.to_numpy()

    metrics, thresholds, alarm_rows = _test_metrics(data, preds, y, va, te, n_boot, log)
    metrics.to_csv(pdir / "metrics.csv", index=False)
    sens = _metrics_after_12h(data, preds, thresholds, y, te, n_boot)
    pd.DataFrame(sens).to_csv(pdir / "metrics_after_12h.csv", index=False)
    stratum = _current_state_stratum(out, data)
    strat = _metrics_by_current_state(stratum, preds, thresholds, y, groups, te, n_boot)
    pd.DataFrame(strat).to_csv(pdir / "metrics_by_current_state.csv", index=False)
    if "lightgbm_no_lactate" in pt:
        abl = _lactate_ablation(pt, preds, thresholds, stratum, y, groups, va, te, n_boot)
        pd.DataFrame(abl).to_csv(pdir / "metrics_ablation_no_lactate.csv", index=False)
        log("ablation: " + "; ".join(f"{d['subset']}/{d['model']} AUROC {d['auroc']:.3f} AUPRC {d['auprc']:.3f}" for d in abl))
    log("by current state (lightgbm): " + "; ".join(f"{d['stratum']} n={d['n']} pos={d['positives']} AUROC {d.get('auroc', np.nan):.3f} AUPRC {d.get('auprc', np.nan):.3f}" for d in strat if d["model"] == "lightgbm"))
    log("after-12h subset: " + ", ".join(f"{d['model']} AUROC {d['auroc']:.3f} AUPRC {d['auprc']:.3f}" for d in sens))
    alarms = pd.DataFrame(alarm_rows); alarms.to_csv(pdir / "alarm_metrics.csv", index=False)
    cal, curves = _calibration_tables(preds, y, va, te)
    cal.to_csv(pdir / "calibration.csv", index=False)
    curves.to_csv(pdir / "reliability_curves.csv", index=False)
    best = metrics.sort_values("auprc", ascending=False).model.iloc[0]
    sub = pd.concat([ev.subgroup_table(data.meta.iloc[te], static, preds[m][te], thresholds[m], m) for m in dict.fromkeys(["logistic", "lightgbm", best])])
    sub.to_csv(pdir / "subgroup_metrics.csv", index=False)
    json.dump({"thresholds": thresholds, "best_model_test_auprc": best, "n_train": int(len(data.idx("train"))), "n_val": int(len(va)),
               "n_test": int(len(te))}, open(pdir / "run_info.json", "w"), indent=2)
    _save_figures(out, data, grid, preds, thresholds, metrics, curves, cal, sub, alarms, y, te)
    log(f"task2 evaluation complete ({time.time() - t0:.0f}s)")
    return {"metrics": metrics, "metrics_after_12h": pd.DataFrame(sens), "metrics_by_state": pd.DataFrame(strat), "alarms": alarms, "calibration": cal, "subgroups": sub, "best": best}


# ------------------------------------------------------------------ evaluation steps (run에서 순서대로 호출)
def _test_metrics(data: PredictionData, preds: dict[str, np.ndarray], y: np.ndarray, va: np.ndarray, te: np.ndarray,
                  n_boot: int, log: Log) -> tuple[pd.DataFrame, dict[str, float], list[dict]]:
    """모델마다 validation F1 최대 임계값 → test 지표·calibration CI·alarm 지표 (모두 환자 bootstrap)."""
    rows, thresholds, alarm_rows = [], {}, []
    for k in MODELS:
        p = preds[k]
        thr = ev.select_threshold(y[va], p[va]); thresholds[k] = thr
        r = ev.bootstrap_metrics(y[te], p[te], data.meta.subject_id.to_numpy()[te], thr, n_boot=n_boot)
        r.update({"model": k, "threshold": thr, **ev.calibration_ci(y[te], p[te], data.meta.subject_id.to_numpy()[te], n_boot=n_boot)})
        rows.append(r)
        alarm_rows.append({"model": k, **ev.alarm_evaluation(data.meta.iloc[te], p[te], thr, n_boot=n_boot)})
        log(f"{k}: AUROC {r['auroc']:.3f} [{r['auroc_lo']:.3f}, {r['auroc_hi']:.3f}]  AUPRC {r['auprc']:.3f} [{r['auprc_lo']:.3f}, {r['auprc_hi']:.3f}]")
    metrics = pd.DataFrame(rows)[["model", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi", "recall", "recall_lo", "recall_hi",
                                  "precision", "precision_lo", "precision_hi", "threshold", "brier", "brier_lo", "brier_hi", "ece", "ece_lo", "ece_hi"]]
    metrics["test_positive_rate"] = y[te].mean(); metrics["n_test"] = len(te)
    return metrics, thresholds, alarm_rows


def _metrics_after_12h(data: PredictionData, preds: dict[str, np.ndarray], thresholds: dict[str, float], y: np.ndarray,
                       te: np.ndarray, n_boot: int) -> list[dict]:
    """민감도: 입실 후 12h 이후 시점만 (onset 절반이 입실 5h 안이라 '입실 직후' 효과를 분리)."""
    late = te[data.meta.hours_in_stay.to_numpy()[te] >= 12]
    sens = []
    for k in MODELS:
        r = ev.bootstrap_metrics(y[late], preds[k][late], data.meta.subject_id.to_numpy()[late], thresholds[k], n_boot=n_boot)
        sens.append({"model": k, "subset": "hours_in_stay >= 12", "n": len(late), "positives": int(y[late].sum()), **r})
    return sens


def _current_state_stratum(out: Path, data: PredictionData) -> np.ndarray:
    """예측 시점의 현재 상태 (2-state에서 '정상'에는 기준 하나만 충족한 시간이 섞여 있음)."""
    st = pd.read_parquet(out / "cache/states.parquet", columns=["stay_id", "timestamp", "lbl_lactate", "lbl_map", "lbl_vaso"])
    mm = data.meta[["stay_id", "timestamp"]].merge(st, on=["stay_id", "timestamp"], how="left")
    lac_hi = mm.lbl_lactate.to_numpy() >= 2
    hemo = (mm.lbl_map.to_numpy() <= 65) | (mm.lbl_vaso.to_numpy() == 1)
    fully = (mm.lbl_lactate.to_numpy() < 2) & (mm.lbl_map.to_numpy() > 65) & (mm.lbl_vaso.to_numpy() == 0)
    return np.select([lac_hi, hemo, fully], ["lactate ≥ 2 only", "MAP ≤ 65 or vasopressor only", "fully normal"], "partly unmeasured")


def _metrics_by_current_state(stratum: np.ndarray, preds: dict[str, np.ndarray], thresholds: dict[str, float], y: np.ndarray,
                              groups: np.ndarray, te: np.ndarray, n_boot: int) -> list[dict]:
    """현재 상태 층별 test 지표 (양성 10개 이상인 층만 지표 계산)."""
    strat = []
    for name in ["fully normal", "lactate ≥ 2 only", "MAP ≤ 65 or vasopressor only", "partly unmeasured"]:
        idx = te[stratum[te] == name]
        for k in MODELS:
            row = {"stratum": name, "model": k, "n": len(idx), "positives": int(y[idx].sum()), "positive_rate": float(y[idx].mean()) if len(idx) else np.nan}
            if y[idx].sum() >= 10:
                row.update(ev.bootstrap_metrics(y[idx], preds[k][idx], groups[idx], thresholds[k], n_boot=n_boot))
            strat.append(row)
    return strat


def _lactate_ablation(pt: pd.DataFrame, preds: dict[str, np.ndarray], thresholds: dict[str, float], stratum: np.ndarray,
                      y: np.ndarray, groups: np.ndarray, va: np.ndarray, te: np.ndarray, n_boot: int) -> list[dict]:
    """절제 실험: LightGBM 전체 feature vs lactate feature를 뺀 LightGBM (전체, 완전 정상, lactate ≥ 2만)."""
    p_nl = pt.lightgbm_no_lactate.to_numpy(); thr_nl = ev.select_threshold(y[va], p_nl[va])
    abl = []
    for name, idx in [("all test hours", te), ("fully normal", te[stratum[te] == "fully normal"]), ("lactate ≥ 2 only", te[stratum[te] == "lactate ≥ 2 only"])]:
        for k, pp, th in [("lightgbm", preds["lightgbm"], thresholds["lightgbm"]), ("lightgbm_no_lactate", p_nl, thr_nl)]:
            abl.append({"subset": name, "model": k, **ev.bootstrap_metrics(y[idx], pp[idx], groups[idx], th, n_boot=n_boot)})
    return abl


def _calibration_tables(preds: dict[str, np.ndarray], y: np.ndarray, va: np.ndarray, te: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """모델 × (raw, Platt, isotonic)의 test Brier·ECE와 reliability curve. 보정기는 validation으로 fit."""
    cal_rows, curves = [], []
    for k in MODELS:
        p = preds[k]
        for method in ["raw", "platt", "isotonic"]:
            q = p[te] if method == "raw" else ev.Calibrator(method).fit(p[va], y[va]).transform(p[te])
            cal_rows.append({"model": k, "method": method, "brier": float(np.mean((q - y[te]) ** 2)), "ece": ev.expected_calibration_error(y[te], q),
                             "mean_pred": float(q.mean()), "observed": float(y[te].mean())})
            c = ev.reliability_curve(y[te], q); c["model"], c["method"] = k, method; curves.append(c)
    return pd.DataFrame(cal_rows), pd.concat(curves)


def _save_figures(out: Path, data: PredictionData, grid: pd.DataFrame, preds: dict[str, np.ndarray], thresholds: dict[str, float],
                  metrics: pd.DataFrame, curves: pd.DataFrame, cal: pd.DataFrame, sub: pd.DataFrame, alarms: pd.DataFrame,
                  y: np.ndarray, te: np.ndarray) -> None:
    """output/figures/pred_*.png 9개를 그린다. SHAP·계수·학습 기록은 fit 단계에서 저장한 파일을 읽는다."""
    pdir, fdir = out / "prediction", out / "figures"
    shap_df, Xte = pd.read_parquet(out / "cache/shap_test.parquet"), pd.read_parquet(out / "cache/X_test.parquet")
    imp = pd.read_csv(pdir / "lightgbm_shap_importance.csv"); coef = pd.read_csv(pdir / "logistic_coefficients.csv")
    fig_roc_pr(y[te], {k: preds[k][te] for k in MODELS}, metrics, fdir / "pred_roc_pr.png")
    fig_metric_ci(metrics, fdir / "pred_metrics_ci.png")
    fig_calibration(curves, cal, fdir / "pred_calibration.png")
    fig_subgroup(sub[sub.model == "lightgbm"], "lightgbm", fdir / "pred_subgroups.png")
    fig_shap(shap_df, Xte, imp, fdir / "pred_shap_global.png")
    fig_lr_coef(coef, fdir / "pred_lr_coefficients.png")
    fig_patient_timeline(data, preds["lightgbm"], thresholds["lightgbm"], shap_df, te, grid, fdir / "pred_patient_timeline.png")
    fig_alarms(alarms, fdir / "pred_alarm_tradeoff.png", data, preds, te, y)
    hist = pd.read_csv(pdir / "dl_training_history.csv"); fig_learning(hist, fdir / "pred_dl_learning_curves.png")


# ------------------------------------------------------------------ figures
def pretty(feature: str) -> str:
    """feature 이름("lactate__max") → 그림용 영어 이름("Lactate · 12h max")."""
    from ..eda import PRETTY
    base, _, stat = feature.partition("__")
    extra = {"vasoactive_minutes": "Vasoactive minutes/h", "hours_in_stay": "Hours since ICU admission",
             "invasive_ventilation": "Invasive ventilation", "antibiotic_active": "Antibiotic active",
             "dobutamine_rate": "Dobutamine", "milrinone_rate": "Milrinone", "blood_culture_recent": "Blood culture (24h)",
             "rbc_transfusion_ml": "RBC transfusion", "vaso_bolus": "Vasopressor bolus", "weight_kg": "Weight",
             "gcs_verbal_not_testable": "GCS verbal not testable", "congestive_heart_failure": "CHF", "age": "Age",
             "noninvasive_ventilation": "NIV", "rrt": "Renal replacement therapy"}
    name = extra.get(base) or PRETTY.get(base, base).split(" (")[0]
    stat_map = {"last": "last", "mean": "12h mean", "min": "12h min", "max": "12h max", "slope": "12h slope", "n_obs": "# measured"}
    return f"{name} · {stat_map.get(stat, stat)}" if stat else name


def fig_roc_pr(y: np.ndarray, preds: dict[str, np.ndarray], metrics: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    m = metrics.set_index("model")
    for k, p in preds.items():
        c = viz.MODEL_COLORS[k]
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=c, label=f"{viz.MODEL_NAMES[k]}  {m.auroc[k]:.3f}")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=c, label=f"{viz.MODEL_NAMES[k]}  {m.auprc[k]:.3f}")
    axes[0].plot([0, 1], [0, 1], color=viz.MUTED, linewidth=1, linestyle="--")
    axes[1].axhline(y.mean(), color=viz.MUTED, linewidth=1, linestyle="--")
    axes[1].text(0.98, y.mean() + 0.01, f"prevalence {y.mean():.3f}", ha="right", fontsize=9, color=viz.INK2)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve (test set)")
    axes[0].legend(title="AUROC", loc="lower right"); axes[1].legend(title="AUPRC", loc="upper right")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_metric_ci(metrics: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    order = metrics.model.tolist()[::-1]
    for ax, k, title in zip(axes, ["auroc", "auprc", "recall", "precision"], ["AUROC", "AUPRC", "Recall", "Precision"]):
        mm = metrics.set_index("model").loc[order]
        yy = np.arange(len(order))
        ax.hlines(yy, mm[f"{k}_lo"], mm[f"{k}_hi"], color=[viz.MODEL_COLORS[o] for o in order], linewidth=3, alpha=0.5)
        ax.scatter(mm[k], yy, color=[viz.MODEL_COLORS[o] for o in order], s=50, zorder=3)
        for yi, v in zip(yy, mm[k]):
            ax.text(v, yi + 0.25, f"{v:.3f}", ha="center", fontsize=8.5)
        ax.set_title(title); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(np.arange(len(order)), [viz.MODEL_NAMES[o] for o in order])
    fig.suptitle("Test performance with patient-level bootstrap 95% CI (threshold = max F1 on validation)", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_calibration(curves: pd.DataFrame, cal: pd.DataFrame, path: Path) -> Path:
    models = ["logistic", "lightgbm", "grud"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, k in zip(axes, models):
        lim = 0
        for method, c, ls in [("raw", viz.SERIES[7], "-"), ("platt", viz.SERIES[3], "--"), ("isotonic", viz.SERIES[0], "-")]:
            d = curves[(curves.model == k) & (curves.method == method)]
            e = cal[(cal.model == k) & (cal.method == method)].iloc[0]
            ax.plot(d.mean_pred, d.observed, marker="o", markersize=5, color=c, linestyle=ls,
                    label=f"{method}: ECE {e.ece:.4f}, Brier {e.brier:.4f}")
            lim = max(lim, d.mean_pred.max(), d.observed.max())
        ax.plot([1e-4, 1], [1e-4, 1], color=viz.MUTED, linewidth=1, linestyle=":")
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(5e-4, 1); ax.set_ylim(5e-4, 1)
        ax.set(xlabel="Mean predicted risk (log, tail-weighted bins)", ylabel="Observed positive rate (log)", title=viz.MODEL_NAMES[k])
        ax.legend(fontsize=8.5, loc="upper left")
    fig.suptitle("Calibration on the test set: before and after recalibration fitted on validation", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_subgroup(sub: pd.DataFrame, model: str, path: Path) -> Path:
    s = sub[sub.auroc.notna()].copy()
    s["label"] = s.attribute.str.replace("_", " ").str.capitalize() + ": " + s.group.astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.38 * len(s) + 1.5), sharey=True)
    yy = np.arange(len(s))[::-1]
    cmap = {a: viz.SERIES[i] for i, a in enumerate(s.attribute.unique())}
    for ax, k, title in [(axes[0], "auroc", "AUROC"), (axes[1], "auprc", "AUPRC")]:
        cols = [cmap[a] for a in s.attribute]
        ax.hlines(yy, s[f"{k}_lo"], s[f"{k}_hi"], color=cols, linewidth=3, alpha=0.45)
        ax.scatter(s[k], yy, color=cols, s=40, zorder=3)
        ax.set_title(f"{title} ({viz.MODEL_NAMES[model]})"); ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, [f"{l}  (n={n:,}, pos={p})" for l, n, p in zip(s.label, s.n, s.positives)])
    fig.suptitle("Subgroup performance on the test set (95% CI, patient bootstrap)", x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    return viz.save(fig, path)


def fig_shap(shap_df: pd.DataFrame, X: pd.DataFrame, imp: pd.DataFrame, path: Path, top: int = 15) -> Path:
    feats = imp.feature.head(top).tolist()[::-1]
    rng = np.random.default_rng(0)
    sample = rng.choice(len(shap_df), min(6000, len(shap_df)), replace=False)
    fig, ax = plt.subplots(figsize=(9.5, 7))
    for i, f in enumerate(feats):
        s = shap_df[f].to_numpy()[sample]
        x = X[f].to_numpy()[sample]
        ok = ~np.isnan(x)
        rank = np.full(len(x), 0.5)
        if ok.sum() > 1:
            lo, hi = np.nanpercentile(x, [5, 95])
            rank[ok] = np.clip((x[ok] - lo) / max(hi - lo, 1e-9), 0, 1)
        jitter = rng.normal(0, 0.12, len(s))
        ax.scatter(s[~ok], i + jitter[~ok], c=viz.MUTED, s=4, alpha=0.4, linewidths=0)
        sc = ax.scatter(s[ok], i + jitter[ok], c=rank[ok], cmap=viz.DIV, s=4, alpha=0.6, linewidths=0, vmin=0, vmax=1)
    ax.axvline(0, color=viz.MUTED, linewidth=1)
    ax.set_yticks(range(len(feats)), [pretty(f) for f in feats])
    ax.set_xlabel("SHAP value (log-odds contribution to predicted risk)")
    ax.set_title("LightGBM: top 15 features by mean |SHAP| (test set)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01, fraction=0.03)
    cb.set_ticks([0, 1], labels=["low", "high"]); cb.set_label("Feature value (gray = missing)")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_lr_coef(coef: pd.DataFrame, path: Path, top: int = 15) -> Path:
    c = coef.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.barh(range(len(c)), c.coef, color=[viz.SERIES[7] if v > 0 else viz.SERIES[0] for v in c.coef])
    ax.axvline(0, color=viz.MUTED, linewidth=1)
    ax.set_yticks(range(len(c)), [pretty(f) for f in c.feature])
    ax.set_xlabel("Standardized coefficient (log-odds per 1 SD)")
    ax.set_title("Logistic regression: largest coefficients")
    ax.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_patient_timeline(data: PredictionData, p: np.ndarray, thr: float, shap_df: pd.DataFrame, te: np.ndarray,
                         grid: pd.DataFrame, path: Path) -> Path:
    """test 환자 1명: onset ≥ 24h, (onset 전 8h 최대 위험) − (12h 이전 최대 위험)이 가장 큰 stay를 규칙으로 고른다 (cherry-pick 방지용 고정 규칙)."""
    meta = data.meta.assign(p=p, pos=np.arange(len(p)))
    m = meta[(meta.split == "test") & meta.first_onset.notna()].copy()
    m["h_to_onset"] = (m.first_onset - m.timestamp).dt.total_seconds() / 3600
    onset_hours = m.hours_in_stay + m.h_to_onset
    m = m[onset_hours >= 24]
    late = m[m.h_to_onset <= 8].groupby("stay_id").p.max()
    e = m[m.h_to_onset > 12].groupby("stay_id").p
    early = e.max().where(e.size() >= 6)
    score = (late - early).dropna().sort_values(ascending=False)
    stay = score.index[0]
    g = meta[meta.stay_id == stay].sort_values("timestamp")
    gr = grid[grid.stay_id == stay].sort_values("timestamp")
    onset_h = float(g.hours_in_stay.iloc[0] + (g.first_onset.iloc[0] - g.timestamp.iloc[0]).total_seconds() / 3600)
    win = g[(onset_h - g.hours_in_stay) <= 8]
    i_peak = win.p.idxmax()
    pos_in_test = int(np.flatnonzero(te == g.loc[i_peak, "pos"])[0])
    contrib = shap_df.iloc[pos_in_test].sort_values(key=np.abs, ascending=False).head(8)
    x0, x1 = max(0, onset_h - 30), onset_h + 3
    gr = gr[(gr.hours_in_stay >= x0) & (gr.hours_in_stay <= x1)]
    fig = plt.figure(figsize=(15, 7))
    gs = fig.add_gridspec(4, 2, width_ratios=[1.7, 1], hspace=0.25, wspace=0.35)
    axs = [fig.add_subplot(gs[0, 0])]
    for i in range(1, 4):
        axs.append(fig.add_subplot(gs[i, 0], sharex=axs[0]))
    axs[0].plot(g.hours_in_stay, g.p, color=viz.SERIES[1], marker="o", markersize=3)
    axs[0].axhline(thr, color=viz.SERIES[7], linestyle="--", linewidth=1)
    axs[0].text(x0 + 0.3, thr, " alarm threshold", fontsize=8.5, color=viz.SERIES[7], va="bottom")
    axs[0].set_ylabel("Predicted\nrisk")
    axs[0].set_title(f"Example test patient (rule-selected): circulatory failure onset at hour {onset_h:.0f}")
    axs[1].plot(gr.hours_in_stay, gr.map_raw, "o", color=viz.SERIES[0], markersize=3); axs[1].axhline(65, color=viz.MUTED, linestyle=":", linewidth=1)
    axs[1].set_ylabel("MAP\n(mmHg)")
    axs[2].step(gr.hours_in_stay, gr.ne_eq, color=viz.SERIES[6], where="post"); axs[2].set_ylabel("NE-eq\n(mcg/kg/min)")
    axs[3].plot(gr.hours_in_stay, gr.lactate_raw, "o", color=viz.SERIES[3], markersize=6); axs[3].axhline(2, color=viz.MUTED, linestyle=":", linewidth=1)
    axs[3].set_ylabel("Lactate\n(mmol/L)"); axs[3].set_xlabel("Hours since ICU admission")
    for ax in axs:
        ax.axvline(onset_h, color=viz.SERIES[7], linewidth=1.5)
        ax.axvspan(onset_h - 8, onset_h, color=viz.SERIES[7], alpha=0.07)
        ax.set_xlim(x0, x1)
    for ax in axs[:-1]:
        plt.setp(ax.get_xticklabels(), visible=False)
    axs[0].text(onset_h - 4, axs[0].get_ylim()[1] * 0.92, "8 h before onset", ha="center", fontsize=8.5, color=viz.SERIES[7])
    ax3 = fig.add_subplot(gs[:, 1])
    c = contrib.iloc[::-1]
    ax3.barh(range(len(c)), c.values, color=[viz.SERIES[7] if v > 0 else viz.SERIES[0] for v in c.values])
    ax3.set_yticks(range(len(c)), [pretty(f) for f in c.index]); ax3.axvline(0, color=viz.MUTED, linewidth=1)
    ax3.set_title(f"Top SHAP contributions at hour {g.loc[i_peak, 'hours_in_stay']:.0f}\n(risk {g.loc[i_peak, 'p']:.2f})")
    ax3.set_xlabel("Contribution (log-odds)"); ax3.grid(axis="y", visible=False)
    return viz.save(fig, path)


def fig_alarms(alarms: pd.DataFrame, path: Path, data: PredictionData, preds: dict[str, np.ndarray], te: np.ndarray,
               y: np.ndarray) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    meta = data.meta.iloc[te]
    for k in ["logistic", "lightgbm", "grud"]:
        p = preds[k][te]
        rec, prec, rate = [], [], []
        for q in np.quantile(p, [0.80, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99, 0.995]):
            a = ev.alarm_evaluation(meta, p, q, n_boot=0)
            rec.append(a["event_recall"]); prec.append(a["alarm_precision"]); rate.append(a["alarms_per_patient_day"])
        axes[0].plot(rec, prec, marker="o", color=viz.MODEL_COLORS[k], label=viz.MODEL_NAMES[k])
        axes[1].plot(rate, rec, marker="o", color=viz.MODEL_COLORS[k], label=viz.MODEL_NAMES[k])
    axes[0].set(xlabel="Event recall (onsets with ≥1 alarm in prior 8 h)", ylabel="Alarm precision", title="Event-level alarm performance (Hyland 2020 style)")
    axes[1].set(xlabel="Alarms per patient-day (4 h silencing)", ylabel="Event recall", title="Recall vs. alarm burden")
    axes[0].legend(); axes[1].legend()
    fig.tight_layout()
    return viz.save(fig, path)


def fig_learning(hist: pd.DataFrame, path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for k, g in hist.groupby("model"):
        axes[0].plot(g.epoch, g.train_loss, marker="o", color=viz.MODEL_COLORS[k], label=viz.MODEL_NAMES[k])
        axes[1].plot(g.epoch, g.val_auprc, marker="o", color=viz.MODEL_COLORS[k], label=viz.MODEL_NAMES[k])
    axes[0].set(xlabel="Epoch", ylabel="Training BCE loss", title="Training loss"); axes[1].set(xlabel="Epoch", ylabel="Validation AUPRC", title="Validation AUPRC (early stopping, patience 3)")
    axes[1].legend(); fig.tight_layout(); return viz.save(fig, path)
