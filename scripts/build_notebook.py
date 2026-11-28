"""notebook.ipynb 생성기 (Task 1–4 전체 시연). 셀 내용은 여기서 관리한다.

실행 (레포 루트에서):
    uv run python scripts/build_notebook.py            # 셀만 다시 쓰기 (출력 없음)
    uv run python scripts/build_notebook.py --execute  # nbclient로 위에서 아래로 실행해 출력까지 저장
notebook.ipynb를 직접 고치지 말고 이 파일을 고친 뒤 다시 생성한다.
"""
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
md("""# HSE Final Project — Circulatory Failure: Prediction, Phenotyping, Treatment Policy

ICU EHR(환자 4,000명, ICU stay 7,340건)에서 **순환부전(circulatory failure)** 을 타깃으로 네 Task를 한 파이프라인으로 수행한다.

| Task | 내용 | 구현 |
|---|---|---|
| 1 | concept 39개 매핑, 정제, EDA, 1시간 grid, 라벨 | `src/io.py`, `src/preprocessing/*`, `src/tasks/task1_eda.py` |
| 2 | 8시간 전 예측: LR · LightGBM · LSTM · GRU-D · Transformer | `src/modeling/*`, `src/tasks/task2_prediction.py` |
| 3 | 첫 24시간 표현형 (KMeans) | `src/tasks/task3_phenotyping.py` |
| 4 | 수액·승압제 tabular MDP | `src/tasks/task4_policy.py` |

모든 규칙은 `config/*.yaml`, 근거는 `docs/decisions.md`와 `report.md`. seed 383.
이 노트북은 위에서 아래로 한 번에 실행된다. 무거운 학습 결과는 `output/cache`에 저장되고, 캐시가 없으면 자동으로 다시 학습한다 (`REFIT`)."""),
code("""import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
warnings.filterwarnings("ignore")
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
OUT = ROOT / "output"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40); pd.set_option("display.precision", 3)
REFIT = not (OUT / "cache/pred_neural.parquet").exists()   # True로 바꾸면 Task 2 모델을 처음부터 다시 학습
print("REFIT =", REFIT)
def show(name, width=900):
    display(Image(filename=str(OUT / "figures" / name), width=width))"""),
md("""## Task 1. 데이터 준비

### 1-1. 로드와 concept 매핑
- `observation`(9,300만 행)은 통째로 읽지 않고 concept itemid만 pyarrow 필터로 읽는다.
- `config/concept_map.yaml`이 itemid 지식의 유일한 출처다. 로드할 때 concept ≥ 25, 5개 테이블 각 ≥ 1, itemid 중복 소속 금지, 근거 필수를 검증한다.
- 정제 → 환자 단위 분할 → 1시간 grid → 순환부전 상태 → 라벨까지 한 번에 만든다."""),
code("""from src.pipeline import run_preprocessing
pre = run_preprocessing(ROOT / "dataset", OUT)
cmap = pre["cmap"]
print({t: len(cmap.by_table(t)) for t in ["static", "observation", "input", "output", "procedure"]}, "total", len(cmap.concepts))
pd.read_csv(OUT / "concept_candidates.csv").groupby(["table", "concept"]).agg(itemids=("itemid", lambda s: ", ".join(map(str, s))), raw_rows=("raw_rows", "sum"), evidence=("evidence", "first")).head(45)"""),
md("""### 1-2. 정제 (outlier, 중복, 시간 오류, 불일치)
값이 이상하면 행을 지우지 않고 값만 결측으로 바꾼다. 단계마다 영향받은 레코드 수를 남긴다 (`output/eda/refining_waterfall.csv`)."""),
code("""wf = pd.read_csv(OUT / "eda/refining_waterfall.csv")
display(wf.assign(step=wf.step.str.replace(r"^6_outlier_.*", "6_outlier (all)", regex=True)).groupby(["step", "effect"]).n.sum().reset_index())
show("eda_refining_waterfall.png", 750)"""),
md("### 1-3. EDA: 코호트, 분포, 결측률, 측정 빈도"),
code("""from src.tasks import task1_eda
t1 = task1_eda.run(pre["tables"], cmap, pre["refined"], pre["grid"], pre["labels"], pre["splits"].to_frame(), OUT, coverage=pre["coverage"])
display(t1["cohort"])
display(t1["variable_stats"][["variable", "records", "mean", "std", "min", "q25", "median", "q75", "max", "stays_with_any_pct", "hours_missing_raw_pct", "hours_missing_after_ffill_pct", "interval_median_h"]])"""),
code("""for f in ["eda_cohort.png", "eda_distributions.png", "eda_missingness.png", "eda_measurement_intervals.png"]:
    show(f)"""),
md("""### 1-4. 라벨: circulatory failure (Hyland et al. 2020 → 1시간 grid)
- 상태: lactate ≥ 2 mmol/L 이면서 (MAP ≤ 65 mmHg 또는 승압제·강심제 ≥ 30분/시간).
- 라벨용 lactate는 Hyland 보간(미래 측정 사용)을 **라벨에만** 쓴다. 모델 입력은 과거 방향 fill만.
- 첫 onset 이전, 현재 상태 정상인 시점만 예측 대상. onset이 (t, t+8h]에 있으면 1.
- 양성 비율을 먼저 보고한다."""),
code("""display(pd.read_csv(OUT / "eda/label_summary.csv"))
display(pd.read_csv(OUT / "eda/label_definition_sensitivity.csv"))
display(pre["labels"].label_reason.value_counts().rename("grid hours"))
show("label_onset_and_prevalence.png")"""),
md("""## Task 2. 예측 모델

- 입력: 직전 12시간 창의 last·mean·min·max·slope·측정 횟수(tabular), 12×58 시퀀스 + mask + 경과시간(DL).
- 학습 train / 조기 종료·C 선택·임계값·보정기 validation / 지표 test. 임계값은 validation F1 최대.
- CI는 환자 단위 bootstrap 1,000회.
- lightgbm과 torch는 같은 프로세스에서 libomp 충돌이 나므로 tabular와 DL을 별도 프로세스로 학습한다."""),
code("""from src.tasks import task2_prediction
t2 = task2_prediction.run(OUT, refit=REFIT, log=print)
t2["metrics"]"""),
code("""display(t2["alarms"])
show("pred_roc_pr.png"); show("pred_metrics_ci.png"); show("pred_alarm_tradeoff.png")"""),
md("### 2-2. Calibration, subgroup"),
code("""display(t2["calibration"].pivot(index="model", columns="method", values=["brier", "ece"]))
show("pred_calibration.png")
sub = t2["subgroups"]
display(sub[sub.model == "lightgbm"][["attribute", "group", "n", "positives", "auroc", "auroc_lo", "auroc_hi", "auprc", "auprc_lo", "auprc_hi"]])
show("pred_subgroups.png")"""),
md("### 2-3. 해석: LR 계수, LightGBM SHAP, 환자 1명 타임라인"),
code("""display(pd.read_csv(OUT / "prediction/logistic_coefficients.csv").head(15))
display(pd.read_csv(OUT / "prediction/lightgbm_shap_importance.csv").head(15))
show("pred_lr_coefficients.png", 700); show("pred_shap_global.png", 750); show("pred_patient_timeline.png")
show("pred_dl_learning_curves.png", 800)"""),
md("""## Task 3. 표현형 (Phenotyping)
ICU 입실 후 첫 24시간 요약(활력 평균, 검사 최악값, 처치 강도, 나이)으로 KMeans. train으로 fit, val/test는 할당만.
k는 silhouette·elbow·임상 해석으로 정한다."""),
code("""from src.tasks import task3_phenotyping
t3 = task3_phenotyping.run(pre["grid"], pre["labels"], pre["tables"]["static"], pre["splits"].to_frame(), OUT, log=print)
display(pd.read_csv(OUT / "phenotyping/k_selection.csv")); display(pd.read_csv(OUT / "phenotyping/silhouette.csv"))
cols = ["stays", "proportion", "death_adm_rate", "cf_any_rate", "cf_after_24h_rate", "age", "map_mean", "lactate_max", "ne_eq_max", "creatinine_max", "bilirubin_max", "platelets_min", "gcs_motor_min", "ventilation_frac"]
display(t3["summary"][cols].T)"""),
code("""for f in ["pheno_k_selection.png", "pheno_center_heatmap.png", "pheno_outcomes.png", "pheno_pca.png", "pheno_stability.png"]:
    show(f, 800)"""),
md("""### 3-2. 순환부전 환자 표현형 (onset 후 첫 12시간)
타깃 질환 코호트(첫 onset이 있는 stay)를 onset 후 12시간 생리 변수만으로 묶는다. 처치 강도는 입력에서 빼고 결과로 비교해 Task 4와 연결한다.
위 3-1의 입실 표현형은 "입실 시점 위험 분류"로 남긴다."""),
code("""t3cf = task3_phenotyping.run_cf(pre["grid"], pre["labels"], pre["tables"]["static"], pre["splits"].to_frame(), OUT, log=print)
display(pd.read_csv(OUT / "phenotyping_cf/k_selection.csv"))
display(t3cf["summary"][["stays", "proportion", "death_rate", "lactate_max", "map_mean", "creatinine_max", "bilirubin_max", "platelets_min", "ph_min", "urine_ml_sum", "age", "vasopressor_any", "ne_eq_max_median", "fluid_12h_median"]].T)
show("pheno_cf_profiles.png")"""),
md("""## Task 4. 치료 정책 (MDP)
코호트: 첫 순환부전 onset이 있는 stay, [onset − 4h, onset + 48h], 4시간 결정 간격.
state = 4h 블록 임상 변수 KMeans 100개 + 생존·사망 terminal, action = 수액 5 × NE-eq 5, reward = ±100 (원내 생존/사망), γ = 0.99.
train transition으로 전이확률을 추정해 policy iteration으로 푼다."""),
code("""from src.tasks import task4_policy
t4 = task4_policy.run(pre["grid"], pre["labels"], pre["tables"]["static"], pre["splits"].to_frame(), OUT, log=print, cf_assign=t3cf["assign"])
print(json.dumps(t4["definition"], indent=1))
display(t4["ope"]); display(t4["ope_model"]); display(t4["reward_sensitivity"]); display(t4["by_phenotype"])"""),
code("""for f in ["rl_action_heatmaps.png", "rl_actions_by_severity.png", "rl_policy_by_phenotype.png", "rl_ope.png", "rl_dose_difference_mortality.png"]:
    show(f, 850)"""),
md("""## Leakage 점검 요약
아래 assert가 파이프라인 안에서 실행된다. 하나라도 어기면 예외로 멈춘다.
LightGBM test AUROC가 CLAUDE.md의 경보 기준(0.95) 근처라 원인을 따로 분해했다. 현재 상태별 층화와 lactate feature 절제 실험을 함께 본다."""),
code("""from src.preprocessing.splits import Splits
sp = pre["splits"]
checks = {
  "L1 subject split disjoint": not (sp.train & sp.validation or sp.train & sp.test or sp.validation & sp.test),
  "L2 weight median fitted on train only": pre["train_stats"].fitted_on <= sp.train,
  "L4 no label-track / dx / death columns in model input": not any(c.startswith(("lbl_", "dx_", "death", "cf_state", "first_onset")) for c in pd.read_parquet(OUT / "cache/X_test.parquet").columns),
  "L5 every eligible time is before first onset": bool((pre["labels"].loc[pre["labels"].circulatory_failure_eligible, "timestamp"] < pre["labels"].loc[pre["labels"].circulatory_failure_eligible, "first_onset"].fillna(pd.Timestamp.max)).all()),
}
display(pd.Series(checks, name="passed"))
auc = t2["metrics"].set_index("model").auroc
print(f"CLAUDE.md 경보 기준(test AUROC ≥ 0.95): LightGBM {auc['lightgbm']:.3f} → 원인 분석 결과")
display(pd.read_csv(OUT / "prediction/metrics_by_current_state.csv").query("model == 'lightgbm'")[["stratum", "n", "positives", "auroc", "auprc"]])
display(pd.read_csv(OUT / "prediction/metrics_ablation_no_lactate.csv")[["subset", "model", "auroc", "auroc_lo", "auroc_hi", "auprc"]])"""),
]
nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
path = ROOT / "notebook.ipynb"
nbf.write(nb, path)
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    client = NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    nbf.write(nb, path)
print("wrote", path)
