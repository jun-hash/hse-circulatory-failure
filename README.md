# 중환자실 순환부전: 예측 · 표현형 · 치료 정책

고려대 헬스시스템엔지니어링(IMEN) 기말 프로젝트다. ICU EHR(환자 4,000명, ICU stay 7,340건)에서 **순환부전(circulatory failure)** 을 다룬다.
순환부전 정의는 Hyland et al. 2020 (Nat Med)을 따른다. lactate ≥ 2 mmol/L 이면서 MAP ≤ 65 mmHg 이거나 승압제·강심제를 쓰는 상태다.

연구 질문은 하나다.

> **중환자실 순환부전, 데이터로 미리 알고, 나누고, 치료할 수 있을까? 그리고 그 답은 얼마나 믿을 만한가?**

핵심 결과 (자세한 내용과 숫자 출처는 [`report.md`](report.md)의 "핵심 결과"):

- **미리 알기 (Task 2):** LightGBM이 8시간 안 발병을 test AUROC 0.951 [0.932–0.965], AUPRC 0.351 [0.287–0.420]로 예측했다. 실제 발병의 69%를 환자·일당 0.18회 경보로 잡았다. 하지만 성능 대부분은 "이미 lactate가 높은 환자"를 알아본 결과다. 첫 경보가 2시간 이상 앞선 발병은 27%뿐이다.
- **나누기 (Task 3):** 순환부전 환자는 onset 후 12시간 생리로 4개 유형으로 나뉜다 (경증·소변 보존, 심신 저혈압, 간–응고장애, 중증 대사성 쇼크). 원내 사망률은 14–54%로 크게 다르다.
- **치료하기 (Task 4):** 수액·승압제 MDP의 AI 정책은 lactate가 높을수록 수액 대신 승압제 쪽으로 옮겨 갔다. 그러나 off-policy 평가의 유효 표본 수가 1이고, 보상을 조금 바꾸면 행동의 90%가 바뀐다. 그래서 "AI가 의사보다 낫다"고 말할 수 없다.

---

## 빠른 시작

1. **환경.** Python 3.12, [uv](https://docs.astral.sh/uv/)를 쓴다.
   ```bash
   uv sync
   brew install libomp      # macOS에서 LightGBM에 필요
   ```
2. **데이터.** 과제 데이터는 **이 레포에 없다** (수업 제공 데이터라 공유하지 않는다). parquet 6개를 `dataset/`에 넣는다.
   ```
   dataset/
     static.parquet  d_items.parquet  observation.parquet
     input.parquet   output.parquet   procedure.parquet
   ```
   `src/io.py`가 테이블별 행 수를 확인한다. 다른 버전의 데이터면 처음에 멈춘다.
3. **전체 실행.** 둘 중 하나를 쓴다.
   - `notebook.ipynb`를 열고 Restart & Run All
   - 터미널: `uv run python scripts/build_notebook.py --execute` (노트북을 다시 만들고 실행 결과까지 저장)
4. **시간.** 캐시(`output/cache/`)가 없으면 전처리와 모델 학습을 처음부터 한다. M4 Pro에서 약 23분이다 (report.md 1절).
   캐시가 있으면 학습을 건너뛰고 평가와 그림만 다시 만든다 (M4 Pro 약 7분).
5. **테스트.** `uv run pytest -q tests` (분할, 라벨, 누수 assert, ffill 상한을 합성 데이터로 확인).

`notebook.ipynb`는 `scripts/build_notebook.py`가 만든다. 노트북 셀을 고치려면 이 스크립트를 고친 뒤 다시 생성한다.

---

## 폴더 구조

| 폴더 | 내용 |
|---|---|
| `config/` | 모든 전처리·라벨 규칙 (yaml). 코드에 숫자 규칙을 직접 쓰지 않는다 |
| `src/` | 파이프라인 코드. 아래 Task별 설명 참고 |
| `scripts/` | 노트북 생성기, Task별 단독 실행, Phase 1 보조 스크립트 |
| `tests/` | 합성 데이터 단위 테스트 |
| `output/` | 결과 표(csv·json)와 그림(png). `output/cache/`는 재생성 가능한 중간 파일이라 git에 없다 |
| `slides/` | 발표 자료 빌드 스크립트 (결과물은 `output/figures/slides/`) |
| `docs/` | 결정 표(`decisions.md`), 데이터 프로파일, 수업 노트, 설계 스펙 |
| `report.md` | 방법과 결과 전체 보고서 |

`src/` 안은 이렇게 나뉜다.

```
src/
  io.py               데이터 6개 로드 (observation은 itemid 필터로만 읽음)
  pipeline.py         Task 1 전처리 진입점 run_preprocessing()
  preprocessing/      concept 매핑 → EVENTS → 정제 → 환자 분할 → 1시간 grid → 라벨
  eda.py              Task 1 EDA 표·그림 함수
  modeling/           Task 2 입력, LR·LightGBM, DL 3종, 평가(bootstrap CI, 경보, calibration)
  tasks/              Task 1–4 실행 모듈 (task1_eda, task2_prediction, task3_phenotyping, task4_policy)
  viz.py              공통 그림 스타일
```

---

## Task 1 데이터 준비

**하는 일.** 원본 6개 테이블에서 concept 39개(5개 테이블)를 뽑는다. 정제하고, 환자 단위로 나누고, stay × 1시간 grid를 만든다. 마지막으로 순환부전 상태와 8시간 예측 라벨을 붙인다.

**흐름.** `src/pipeline.py`의 `run_preprocessing()`이 아래 순서로 부른다.

1. `preprocessing/concept_mapping.py` — `config/concept_map.yaml` 로드와 검증 (concept ≥ 25, 테이블마다 ≥ 1, 근거 필수)
2. `preprocessing/events.py` — 원본 → EVENTS long table (승압제 rate, 운반 수액 표시, GCS 점수화)
3. `preprocessing/refining.py` — outlier, 중복, 시간 오류, 혈압 불일치 정제. 단계별 영향을 waterfall로 남김
4. `preprocessing/splits.py` — subject 단위 70/15/15 분할 (seed 383)
5. `preprocessing/timeline.py` — 1시간 grid, 과거 방향 제한 ffill, NE-equivalent, 수액·소변·처치 지표
6. `preprocessing/labels.py` — CF 상태 판정, 첫 onset, 예측 가능 시점, 라벨

EDA 표와 그림은 `src/tasks/task1_eda.py`의 `run()`이 만든다.

**설정.** `config/concept_map.yaml`(itemid·단위·생리 범위·ffill 상한·근거), `config/refining.yaml`, `config/timeline.yaml`, `config/labeling.yaml`, `config/task.yaml`.

**주요 산출물.**
- `output/concept_candidates.csv` — concept별 itemid, 원본 행·stay 수, 분포, 근거
- `output/eda/refining_waterfall.csv`, `cohort_table.csv`, `variable_stats.csv`, `measurement_intervals.csv`
- `output/eda/label_summary.csv`, `label_definition_sensitivity.csv`
- `output/figures/eda_*.png`, `output/figures/label_onset_and_prevalence.png`

**결과.**
- 정제로 13,441,760건이 11,134,627건이 됐다.
- grid는 958,110행이다. 예측 시점 370,471개 중 양성은 1.30%다.
- stay의 34.0%가 순환부전을 겪었다. onset 시각 중앙값은 입실 후 5시간이다.
- lactate는 시간의 95%가 측정되지 않는다. 그래서 측정 여부·횟수·경과시간을 모든 모델 입력에 넣었다.

근거: [report.md 2–3절](report.md#2-전처리-방식과-이유), [docs/decisions.md](docs/decisions.md).

---

## Task 2 예측

**하는 일.** 시점 t에서 앞으로 8시간 안에 첫 순환부전이 생길지 예측한다. 입력은 직전 12시간이다.
모델은 Logistic regression(기준선), LightGBM, LSTM, GRU-D, Transformer 5개다.

**진입점.** `src/tasks/task2_prediction.py`
- `fit_tabular()` — LR·LightGBM (+ lactate feature를 뺀 LightGBM)
- `fit_neural()` — LSTM·GRU-D·Transformer
- `run()` — 위 둘을 **별도 프로세스**로 학습한 뒤 test 평가, 경보, calibration, subgroup, 그림
- lightgbm과 torch는 같은 프로세스에서 libomp 충돌로 죽는다. 그래서 두 학습을 나눴다.
- 단독 실행: `uv run python scripts/run_task2.py` (평가만: `--eval-only`)

모델 코드는 `src/modeling/`에 있다 (`inputs.py` 입력, `tabular.py`, `neural.py` + `neural_models.py` 구조, `evaluation.py` 평가).
임계값과 보정기는 validation에서 정하고 test에 그대로 쓴다. CI는 환자 단위 bootstrap 1,000회다.

**주요 산출물.**
- `output/prediction/metrics.csv` — 모델별 AUROC·AUPRC·recall·precision·Brier·ECE와 95% CI
- `output/prediction/alarm_metrics.csv` — 이벤트 단위 경보 평가 (Hyland 방식, 4시간 silencing)
- `output/prediction/metrics_by_current_state.csv`, `metrics_ablation_no_lactate.csv`, `metrics_after_12h.csv` — 성능 출처 분석
- `output/prediction/calibration.csv`, `subgroup_metrics.csv`, `lightgbm_shap_importance.csv`, `logistic_coefficients.csv`
- `output/figures/pred_*.png`

**결과.**
- LightGBM이 가장 좋았다. AUROC 0.951 [0.932–0.965], AUPRC 0.351 [0.287–0.420]. LR 기준선은 AUROC 0.936, AUPRC 0.327이고, DL 3종은 LR을 넘지 못했다.
- 이벤트 단위로는 발병의 69% [62–76%]를 환자·일당 0.18회 경보로 잡았다. 첫 경보가 2시간 이상 앞선 경우는 27%다.
- test 양성의 66%가 이미 lactate ≥ 2인 시간에서 나왔다. 세 기준이 모두 정상인 시간만 보면 AUPRC는 0.020이다.
- lactate feature를 빼면 AUROC가 0.934로 떨어진다. 높은 AUROC는 누수가 아니라 "lactate가 이미 높은 상태"를 알아보는 데서 나온다.

근거와 해석: [report.md Task 2](report.md#task-2-예측--srctaskstask2_predictionpy-srcmodeling).

---

## Task 3 표현형

**하는 일.** KMeans로 두 가지 표현형을 만든다. scaler, 결측 대입값, 클러스터 중심은 train으로만 fit하고 validation/test는 할당만 한다.
- **3-1 순환부전 환자 표현형:** 첫 onset 후 12시간의 생리 변수만 쓴다. 처치 강도는 입력에서 빼고 결과로 비교한다 (Task 4와 연결).
- **3-2 입실 시점 위험 분류:** ICU 입실 후 첫 24시간 요약을 쓴다.

k는 k ≥ 3 중 train silhouette가 가장 높은 값이다. 안정성은 bootstrap·seed ARI로 본다.

**진입점.** `src/tasks/task3_phenotyping.py`
- `run_cf()` — 3-1 순환부전 환자 표현형 (이름은 `name_cf_phenotypes()`의 고정 규칙으로 붙인다)
- `run()` — 3-2 입실 시점 위험 분류
- 단독 실행: `uv run python scripts/run_task3.py` (3-1만)

**주요 산출물.**
- `output/phenotyping_cf/phenotype_characteristics.csv`, `k_selection.csv`, `cluster_centers_z.csv`, `run_info.json`, `output/figures/pheno_cf_profiles.png`
- `output/phenotyping/phenotype_characteristics.csv`, `k_selection.csv`, `silhouette.csv`, `stability_ari.csv`, `output/figures/pheno_*.png`

**결과.**
- 3-1: 순환부전 2,491 stay가 4개 유형으로 나뉜다. 경증·소변 보존 51%, 심신(cardiorenal) 저혈압 24%, 간–응고장애 9%, 중증 대사성 쇼크 15%. 원내 사망률은 14–54%다. bootstrap ARI 중앙값은 0.77이다.
- 3-2: 7,191 stay가 5개 군으로 나뉜다. 원내 사망률은 9–43%다. 단, 입력에 처치 강도가 있어 군집이 진료 행동도 반영한다 (생리 변수만으로 다시 묶으면 ARI 0.35).

근거와 임상 활용: [report.md Task 3](report.md#task-3-표현형--srctaskstask3_phenotypingpy).

---

## Task 4 치료 정책

**하는 일.** 순환부전 환자의 4시간마다 수액·승압제 용량을 tabular MDP로 푼다 (Komorowski et al. 2018 "AI Clinician" 설계).
- 코호트: 첫 onset이 있는 stay, 입원당 1개, [onset − 4h, onset + 48h]
- state: 4시간 블록 임상 변수 20개의 KMeans 100개 + 생존·사망 terminal
- action: 소생 수액 5 bin × NE-equivalent 5 bin = 25개 (약물 희석·운반 수액은 제외)
- reward: 원내 생존 +100, 사망 −100. γ = 0.99
- 풀이: train transition으로 전이확률을 추정하고 policy iteration. train에서 5회 이상 관측된 (state, action)만 허용
- 평가: test에서 WIS·WDR(환자 bootstrap CI), 의사와 일치율, 중증도·표현형별 비교, 보상 설계 민감도

**진입점.** `src/tasks/task4_policy.py`의 `run()`. Task 3-1의 표현형 할당을 `cf_assign`으로 받으면 표현형별 비교도 만든다.
단독 실행: `uv run python scripts/run_task4.py`.

**주요 산출물.**
- `output/rl/mdp_definition.json` — MDP 정의, bin 경계, 일치율
- `output/rl/ope_wis.csv`, `ope_model_based.csv`, `reward_sensitivity.csv`, `policy_by_cf_phenotype.csv`
- `output/rl/action_distribution_clinician.csv`, `action_distribution_ai.csv`
- `output/figures/rl_*.png`

**결과.**
- 2,334개 궤적, 27,572 transition으로 MDP를 풀었다.
- 운반 수액을 분리하자 "의사는 승압제와 항상 수액을 함께 줬다"는 처음 해석이 착시였음이 드러났다.
- AI는 lactate가 높을수록 수액 대신 승압제 쪽으로 옮겨 갔다. 간–응고장애·심신 저혈압 군에서는 의사보다 승압제를 더 권했다.
- WIS의 유효 표본 수가 1이고 WDR도 불안정하다. 중간 보상을 넣으면 행동의 90%가 바뀐다. 정책의 가치와 견고성은 입증되지 않았다.

근거, 임상적 타당성, 한계: [report.md Task 4](report.md#task-4-치료-정책--srctaskstask4_policypy).

---

## 누수 방지와 재현성 규칙

- **환자 단위 분할.** train/validation/test는 subject_id 단위로 나눈다. 같은 환자가 두 split에 들어가지 않는다.
- **train에서만 fit.** 체중 median, 결측 대입값, scaler, KMeans 중심, 용량 bin은 train으로만 fit한다. 임계값과 보정기는 validation에서 정한다.
- **과거 방향 fill만.** forward-fill은 과거 방향으로만, concept별 상한(`config/concept_map.yaml`의 `ffill_hours`)까지만 한다. 미래 측정을 쓰는 lactate 보간은 라벨에만 쓴다.
- **onset 이전만 예측.** 예측 시점은 현재 정상이고 첫 onset 이전인 시간만이다. 어기면 `LeakageError`로 멈춘다.
- **결측을 0으로 두지 않는다.** 소변 기록이 없는 시간은 NaN이다. input·procedure는 그 stay에 기록이 있을 때만 무기록 시간을 0으로 본다.
- **seed 383.** 분할, 모델, KMeans, bootstrap 모두 같은 seed를 쓴다.
- **금지 열 assert.** 라벨 전용 열(`lbl_*`), 진단(`dx_*`), 사망, onset 열이 모델 입력에 들어가면 `inputs.assert_no_leakage`가 멈춘다.

결정마다의 근거와 대안은 [docs/decisions.md](docs/decisions.md)에 한 줄씩 있다.

---

## 발표 자료 다시 만들기

결과물은 `output/figures/slides/HSE_circulatory_failure_{en,ko}.{pptx,pdf}`다 (발표자 노트는 둘 다 한국어).

```bash
cd slides && npm install && cd ..
uv run python scripts/make_slide_figures.py              # 리드타임·lactate 절제 막대그래프
PPTX_SKILL=<pptx skill 폴더> slides/export_pdf.sh       # pptx 2개 생성 → Keynote로 PDF → slides/render/에 QA 이미지
```

필요한 것: Node.js, macOS Keynote, poppler(`pdftoppm`), Pretendard 글꼴(`brew install --cask font-pretendard`).
`PPTX_SKILL`은 테마 스크립트(`scripts/apply_theme.js`)가 있는 외부 폴더로, 이 레포에 포함돼 있지 않다.
