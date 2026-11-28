# HSE Final Project Report — Circulatory Failure

ICU EHR(환자 4,000명, 입원 6,080건, ICU stay 7,340건)에서 **순환부전(circulatory failure, CF)** 을 타깃으로
데이터 준비(Task 1), 8시간 전 예측(Task 2), 표현형(Task 3), 수액·승압제 치료 정책(Task 4)을 하나의 파이프라인으로 수행했다.
모든 숫자는 `output/` 아래 csv에서 나왔고, 모든 설계 결정의 근거·대안은 `docs/decisions.md`에 한 줄씩 있다.

**핵심 결과**

- **Task 1:** 39개 concept(5개 테이블)으로 1시간 grid 958,110행을 만들었다. 예측 시점 370,471개 중 양성은 1.30%이고, stay의 34.0%가 순환부전을 겪었다.
- **Task 2:** LightGBM이 test에서 가장 좋았다. AUROC 0.951 [0.932–0.965], AUPRC 0.351 [0.287–0.420]이고, 실제 발병의 69% [62–76%]를 평균 0.18회/환자·일 경보로 잡았다. LR 기준선은 AUROC 0.936, AUPRC 0.327, DL 3종은 LR을 넘지 못했다. 하지만 이 성능은 대부분 "이미 lactate가 높은 환자가 언제 넘어가는가"를 맞힌 결과다.
  - test 양성의 66%가 lactate ≥ 2인 시간에서 나왔다.
  - 세 기준이 모두 정상인 시간만 보면 AUPRC가 0.020이다.
  - lactate feature를 빼면 AUROC가 0.934로 떨어진다.
  - 첫 경보가 발병 2시간 이상 전에 울린 경우는 27%뿐이다.
- **Task 3:** 두 가지 표현형을 만들었다.
  - **순환부전 환자 표현형** (onset 후 첫 12시간, 2,491 stay): 경증·소변 보존 / 심신(cardiorenal) 저혈압 / 간–응고장애 / 중증 대사성 쇼크 4개. 원내 사망률 14–54%.
  - **입실 시점 위험 분류** (첫 24시간, 7,191 stay): 5개 군, 원내 사망률 9–43%.
- **Task 4:** 2,334개 CF 궤적으로 tabular MDP를 풀었다.
  - 약물 희석·운반 수액을 소생 수액에서 분리하자, "의사는 승압제와 항상 수액을 함께 줬다"는 처음 해석이 운반 수액 때문에 생긴 착시였음이 드러났다.
  - AI는 lactate가 높을수록 수액 대신 승압제 쪽으로 옮겨 갔고, 표현형별로는 간–응고장애·심신 저혈압 군에서 의사보다 승압제를 더 권했다.
  - WIS(ESS 1)와 WDR 모두 불안정하고 중간 보상을 바꾸면 행동의 90%가 바뀌어, 정책 가치와 견고성은 입증되지 않았다.

---

## 1. 폴더와 파일 구조 (config / output / src)

```
config/
  concept_map.yaml        concept 39개 ↔ itemid, 단위·생리 범위·ffill 상한·집계 방식·문헌 근거 (itemid 지식의 유일한 출처)
  refining.yaml           정제 규칙: outlier 처리, 중복, 시간 오류, 불일치, input rate 상한, order 제외
  timeline.yaml           grid 간격 1h, 시간 기준
  labeling.yaml           CF 정의 (lactate ≥ 2, MAP ≤ 65, 승압제 ≥ 30분/h), 보간 규칙, horizon 8h, incident only
  task.yaml               seed 383, 분할 비율 70/15/15
src/
  io.py                   6개 parquet 로드. observation은 itemid 필터로만 읽음, 행 수 검증
  pipeline.py             전처리 진입점: raw → events → 정제 → 분할 → grid → 상태 → 라벨
  preprocessing/
    concept_mapping.py    concept_map.yaml 로드·검증 (≥25개, 5개 테이블, itemid 중복 소속 금지, 근거 필수)
    events.py             원본 테이블 → EVENTS long table (rate·stay 매핑·GCS 텍스트 점수화)
    refining.py           정제 + 단계별 waterfall
    splits.py             환자 단위 분할, meta 대조로 재사용
    timeline.py           1시간 grid (벡터화), 과거 방향 제한 ffill, NE-eq, 수액·소변·처치 지표
    labels.py             CF 상태 판정, 라벨 전용 lactate 보간, 첫 onset, eligible, label_reason
  modeling/
    inputs.py             12h 창 tabular feature + DL 시퀀스, 금지 열 assert
    tabular.py            LR, LightGBM
    neural.py             LSTM·GRU-D·Transformer 학습 루프 (구조는 neural_models.py)
    neural_models.py      실습 코드의 원 논문 구현 (circEWS LSTM, GRU-D, Zerveas Transformer)
    evaluation.py         bootstrap CI, 임계값, alarm 평가, calibration, subgroup
  tasks/
    task1_eda.py  task2_prediction.py  task3_phenotyping.py  task4_policy.py
  eda.py  viz.py          EDA 표·그림, 공통 그림 스타일
output/
  concept_candidates.csv  concept별 itemid, 원본 행·stay 수, 단위, p1/p50/p99, 근거
  splits/                 patient_splits.csv, split_meta.json
  eda/                    cohort_table, variable_stats, measurement_intervals, refining_waterfall, label_summary(+민감도)
  prediction/             metrics, metrics_by_current_state, metrics_ablation_no_lactate, metrics_after_12h, alarm_metrics, calibration, subgroup_metrics, LR 계수, SHAP 중요도, DL 학습 기록
  phenotyping/            입실 24h 표현형: k_selection, silhouette, phenotype_characteristics, stability_ari, cluster_centers_z
  phenotyping_cf/         순환부전 환자 표현형 (onset 후 12h): k_selection, phenotype_characteristics, cluster_centers_z, assignments
  rl/                     mdp_definition, action 분포, ope_wis(+WDR), ope_model_based, reward_sensitivity, policy_by_cf_phenotype, dose_difference_by_stay
  figures/                모든 그림 (영어). slides/ = 발표용
  models/                 lightgbm.txt, lstm.pt, grud.pt, transformer.pt
  cache/                  (제출 제외, 재생성 가능) events, grid, labels, 예측값
notebook.ipynb            위 과정을 위에서 아래로 한 번에 재실행
docs/decisions.md         결정 · 선택 · 근거 · 대안 표 (60여 개)
```

실행: `uv sync` 후 `notebook.ipynb`를 Restart & Run All 한다. `output/cache`가 없으면 전처리와 모델 학습을 처음부터 다시 하고, M4 Pro 기준 약 23분 걸린다. 빈 디렉터리에서 처음부터 실행해 test 지표가 커밋된 값과 소수점 4자리까지 같은 것을 확인했다 (DL 포함, MPS).

---

## 2. 전처리 방식과 이유

### 2.1 concept 선택 (39개, 5개 테이블)

| 테이블 | concept |
|---|---|
| static (5) | 나이, 성별, 키, 입원 맥락(응급/선택, ICU 유형), Charlson 동반질환 9종 |
| observation (23) | HR, SBP, DBP, MAP, CVP, RR, SpO2, 체온, GCS(눈·언어·운동), FiO2, 체중, lactate, creatinine, BUN, 혈소판, bilirubin, WBC, Hb, K, HCO3, glucose, pH, PaO2 |
| input (6) | 승압제(NE·epinephrine·dopamine·phenylephrine·vasopressin → NE-equivalent), 강심제(dobutamine·milrinone), crystalloid, colloid, RBC 수혈, 항생제 |
| output (1) | 소변량 (Foley·자가배뇨·condom·straight cath·OR, GU irrigant 차감) |
| procedure (4) | 침습 환기, 비침습 환기, 신대체요법, 혈액배양 |

**근거.**
- Hyland 2020: CF 정의 변수, 활력징후, 승압제.
- SOFA (Vincent 1996): 혈소판, bilirubin, creatinine, GCS, PaO2/FiO2, 소변.
- Sepsis-3 (Singer 2016): 배양 + 항생제 = 감염 의심.
- Komorowski 2018: 수액, 승압제, 체중.
- KDIGO: creatinine, 소변.
- Charlson: 동반질환.

**itemid 선택 규칙.**
- d_items의 label·description을 검색하고, 후보 itemid별 실제 행 수, stay 수, 단위, 분포를 비교했다 (`output/concept_candidates.csv`).
- 같은 개념·같은 단위·비슷한 분포면 병합했다. 예: creatinine 39 + 1377. 이는 PDF p.4의 예시이기도 하다.
- 혈압은 침습 측정을 우선하고, 없으면 비침습으로 보완했다. 침습 MAP은 stay의 54%에만 있다.
- 승압제의 '(product)' 계열은 unit이 대부분 결측이고 절반이 order 기록이라 용량을 계산할 수 없어 제외했다.
- input 수액은 d_items description에 붙은 분류 태그('crystalloid fluid', 'colloid fluid')로 모았다. flush 용도 수액은 뺐다.
- **운반 수액 분리:** 수액 행 중 같은 입원의 다른 약물 기록과 시작·끝 시각이 정확히 같은 행은 약물 희석·운반 수액으로 본다.
  - crystalloid 투여 행의 88%(부피 60%)가 이 경우였다. 중앙값은 50 mL로, 그렇지 않은 행(253 mL)보다 훨씬 적다.
  - 모델 feature에는 소생 수액(`fluid_ml`)과 운반 수액(`carrier_ml`)을 따로 넣었다. MDP의 수액 action은 소생 수액만 쓴다.

### 2.2 정제 (outlier · 중복 · 시간 오류 · 불일치)

13,441,760건 → 11,134,627건 (`output/figures/eda_refining_waterfall.png`)

| 단계 | 규칙 | 영향 | 근거 |
|---|---|---|---|
| ICU stay 없음 | 외래·병동 기록 제외. input은 hadm + 시각으로 stay에 재매핑 | 1,323,749행 | PDF p.6 |
| 시각 미상·order | `record_type=order`(= `unknown_time=both`, 819,205행으로 정확히 같은 집합) 제외 | 113,786행 (concept 범위) | 투여 미확인, PDF p.7 |
| 시간 오류 | 역전 구간, 입원 기간 밖, ICU 재원 밖 점 기록 | 12,293 + 38,727행 | PDF p.6 |
| 비식별화 값 '___' | 결측 | 96,676값 | 실측 |
| 생리적 outlier | concept별 범위 밖 → 값만 결측 (행 유지) | 13,400값 | Harutyunyan 2019 범위, 실습 config |
| input rate outlier | 약물별 rate 상한(최대 권장 용량 약 2배), 수액 5 L/h | 4,293행 | PDF p.7 "rate로도 판단" |
| 완전 중복 | 1개만 유지 | 662,990행 | PDF p.6 |
| 임상 불일치 | 같은 시각 SBP < DBP면 셋 다 결측, MAP ∉ [DBP, SBP]면 MAP 결측 | 45 + 936값 | PDF p.4 |

- **단위:** °F → °C, lbs → kg, FiO2 % → 비율로 바꿨다. FiO2가 0–20이면 산소 유량(L/min) 오기로 보고 제거했다.
- **is_instant 기록:** endtime이 +30초 placeholder라 rate를 계산하지 않고, bolus로 시작 칸에 넣었다.
- **같은 시간 칸 안 여러 값:** vital은 median, lactate는 max로 집계했다. lactate는 라벨에 민감한 변수라 보수적으로 잡은 것이다.

### 2.3 EDA 요약 (Task 1)

전체 표: `output/eda/variable_stats.csv`, `output/eda/cohort_table.csv`.
그림: `output/figures/eda_distributions.png`, `eda_missingness.png`, `eda_measurement_intervals.png`, `eda_cohort.png`.

- **코호트:** 나이 중앙값 66세, 남성 60%, 응급 입원 90%, ICU 재원 중앙값 71시간(IQR 37–150), 원내 사망 16.9%.

| 변수 | 기록 수 | 중앙값 [IQR] | 측정된 stay % | 측정 간격 중앙값 | 측정 없는 시간 % | fill 후 결측 % |
|---|---|---|---|---|---|---|
| Heart rate | 1,027,916 | 86 [75–99] | 100 | 1 h | 4.2 | 1.1 |
| MAP | 1,014,987 | 76 [68–87] | 99.8 | 1 h | 10.5 | 4.4 |
| SpO2 | 1,009,777 | 97 [95–99] | 99.9 | 1 h | 5.9 | 1.5 |
| Temperature (°C) | 295,673 | 36.9 [36.6–37.4] | 99.0 | 4 h | 70.5 | 5.3 |
| GCS motor | 232,224 | 6 [5–6] | 99.3 | 4 h | 75.9 | 5.4 |
| Glucose | 204,738 | 136 [111–173] | 98.6 | 4 h | 80.4 | 9.8 |
| FiO2 | 181,717 | 0.40 [0.40–0.50] | 74.2 | 3.6 h | 81.9 | 35.1 |
| Creatinine | 138,878 | 1.2 [0.8–2.0] | 97.9 | 11.5 h | 92.6 | 4.8 |
| pH (arterial) | 124,454 | 7.39 [7.33–7.44] | 68.8 | 4.3 h | 93.3 | 60.6 |
| **Lactate** | 83,791 | 1.7 [1.2–2.5] | 78.1 | 5.3 h | **95.4** | **66.9** |
| Bilirubin | 42,509 | 1.0 [0.5–3.3] | 65.7 | 23.2 h | 97.8 | 57.7 |
| CVP | 149,226 | 11 [7–15] | 35.5 | 1 h | 86.6 | 82.6 |

- **해석:** 활력징후는 매시간, lab은 하루 2회 정도 측정된다. lactate는 시간의 95%가 결측이고, 12시간 fill 후에도 67%가 결측이다. 그래서 측정 여부·횟수·경과시간을 모든 모델 입력에 넣었고, 라벨용 lactate는 Hyland 보간을 따로 썼다 (3.2절).
- CVP·PaO2·pH는 침습 라인이 있는 환자에서만 측정돼, 결측 자체가 중증도와 관련된다.

### 2.4 1시간 grid와 결측 처리

- **간격과 크기:** 1시간 간격이다. 순환부전은 급성이라 짧은 간격이 맞고(강의 노트), vital 측정 간격 중앙값도 1h다. stay × 시간으로 958,110행이 나온다.
- **forward-fill 상한:** 과거 방향으로만 채우고, concept별 상한을 측정 간격의 p75–p90에 맞췄다 (`output/eda/measurement_intervals.csv`).
  - vital: 4h
  - GCS·체온·FiO2: 8h
  - lactate·glucose·pH·PaO2: 12h
  - 그 외 lab: 24h
  - 상한을 넘으면 결측으로 둔다.
- **측정 지표:** 모든 측정 변수에 측정 여부(`_observed`), 측정 횟수(`_count`), 마지막 측정 후 경과시간(`_elapsed`)을 남겼다. 측정 빈도 자체가 임상의의 우려를 반영하는 정보이기 때문이다.
- **결측을 0으로 만들지 않는다.** 소변 기록이 없는 시간은 NaN이다 (PDF p.8).
  - 유일한 예외는 input·procedure다. 그 stay에 해당 테이블 기록이 하나라도 있을 때만 무기록 시간을 0으로 본다.
  - 근거: ICU 투약은 기록이 의무다 (Hyland·Komorowski와 같은 가정). 이 가정이 없으면 "승압제 없음"을 판정할 수 없다.
- **SOFA를 쓰지 않은 이유:** 실습 코드의 SOFA는 결측 성분을 0점(정상)으로 처리한다. 그래서 SOFA 대신 성분 변수를 직접 썼다.
- **파생 변수:** PaO2/FiO2 (SOFA 호흡 성분), shock index = HR/SBP.
- **체중:** static에 없어서 observation에서 찾았다. Admission weight → Daily weight → input therapy weight 순서로 쓰고, 그래도 없으면 train 성별 median을 넣었다 (분할 이후에 계산).

### 2.5 Leakage 방지 (모두 코드 안의 assert)

| # | 불변식 | 위치 |
|---|---|---|
| L1 | train/validation/test는 subject 단위로 서로소 | `splits.py` (생성·재사용 시 meta 대조) |
| L2 | 체중 median·결측 대입값·scaler·KMeans·용량 bin·calibrator·임계값은 train(또는 val)에서만 fit | 각 fit 함수가 train 인덱스를 받음 |
| L3 | feature는 시점 t 이전 정보만, ffill은 과거 방향 | `timeline.py`, `inputs.py` (12h 창 = t−11h … t) |
| L4 | 라벨 전용 열(`lbl_*`), `dx_*`, 사망, onset 열은 모델 입력 금지 | `inputs.assert_no_leakage` |
| L5 | 예측 시점은 첫 onset 이전만 | `labels.build_labels` (`LeakageError`) |

`dx_*` 진단은 입원 중 생긴 질환을 포함할 수 있어(PDF p.5) 예측 feature에서 뺐다. 표현형 특성 표에서 사후 기술에만 썼다.

---

## 3. 타깃 질환과 라벨링

### 3.1 왜 circulatory failure인가

한 줄 요약: 흔하고 치명적이면서, 몇 시간 안에 나빠지고 용량을 조절하는 치료가 분명한 질환이라 Task 2–4가 모두 실제 진료 결정으로 이어진다.

- **흔하고 치명적이다 (필요조건).** 이 코호트 stay의 34%가 겪었고, 원내 사망률은 29.6%로 없었던 stay(10.4%)의 약 2.8배다 (`output/eda/cohort_table.csv`). 문헌에서도 ICU 환자의 약 3분의 1이 쇼크를 겪는다 (Vincent & De Backer 2013). 다만 AKI도 흔하고 치명적이어서 이것만으로는 선택 이유가 되지 않는다.
- **치료 수단이 분명하다 (결정적 이유).** 수액과 승압제는 시간 단위로 용량을 조절하고, 혈압과 조직 관류를 바로 바꾼다. 그래서 "4시간마다 얼마나 줄까"라는 Task 4의 MDP 질문이 실제 진료 결정과 같다. 실습 코드의 MDP 행동도 수액 × 승압제로 설계돼 있다. AKI는 신장을 직접 고치는 약이 없어 행동이 투석 시작 여부 정도로 약해진다.
- **정의가 명확하다.** Hyland et al. 2020 (Nat Med)의 세 요소(lactate, MAP, 승압제)가 모두 데이터에 있다. AKI처럼 기준 크레아티닌을 정하거나, ARDS처럼 영상 소견이 필요한 문제가 없다.
- **시간 단위로 진행한다.** 발병까지 중앙값이 입실 후 5시간이고, 실습 설정도 순환부전 8시간·AKI 24시간 예측이다. 8시간 예측이 감시 강화나 승압제 준비 같은 행동으로 이어질 수 있다. 실제 리드타임은 대개 1시간이었다 (Task 2).
- **솔직한 부수 이유.** 수업 예시이고 실습 코드가 정의와 모델을 지원한다. 그래서 차별점은 주제 선택이 아니라, 실습 기본값을 데이터로 검증해 바꾼 깊이에서 보여야 한다 (5절 표).

### 3.2 정의 (Hyland 2020 → 1시간 grid)

시간 칸마다 다음과 같이 판정한다.

> **CF = lactate ≥ 2 mmol/L 이면서 (MAP ≤ 65 mmHg 또는 승압제·강심제 투여 중)**

| 구성 | 원문 (5분 grid) | 이 프로젝트 (1시간 grid) |
|---|---|---|
| 승압제 | 45분 창 중 30분 이상 | 1시간 중 30분 이상 활성 |
| MAP | 측정 방식 병합 | 칸 안 실측 median, 침습 우선, 없으면 직전 2칸 실측까지 |
| lactate | arterial + venous, 측정 사이 보간 (미래 사용 → 라벨에만) | 같은 보간 규칙을 `lbl_lactate`로 구현. 모델 입력 lactate는 과거 방향 fill만 |

- **lactate 보간 규칙:**
  - 측정 사이 두 값이 임계값의 같은 쪽이면 선형 보간한다.
  - 임계값을 넘나들면 간격이 6h 미만일 때만 선형 보간하고, 아니면 앞뒤로 3h씩만 채운다.
  - stay 시작·끝은 정상값이면 무한히, 비정상값이면 3h까지 채운다.
- **상태 판정: 2-state를 주 분석으로 썼다.** 원문은 부분 충족(예: MAP만 낮고 lactate 정상)을 "판단 불가"로 빼는 3-state다. 이 데이터에 그대로 적용하면 eligible 양성 시점이 620개(0.24%)뿐이라 학습이 불가능했다. MIMIC의 lactate 측정 간격 중앙값은 5.3시간이라 판단 불가 시간이 너무 많다. 그래서 기준 미충족이면 정상으로 보는 2-state를 주 분석으로 쓰고, 3-state는 민감도 분석으로 남겼다 (`output/eda/label_definition_sensitivity.csv`).

### 3.3 라벨과 예측 가능 시점

- **onset:** stay에서 CF 상태가 처음 1이 되는 시각. 첫 onset만 쓴다 (incident only).
- **eligible time t:** 현재 상태가 정상이고(판단 불가 제외), t < 첫 onset, 입실 후 ≥ 1h인 시점.
- **label:**
  - onset ∈ (t, t + 8h]이면 1이다.
  - 아니고 8시간 follow-up이 끝났으면 0이다.
  - 퇴실 때문에 8시간을 관찰하지 못했으면 제외한다 (25,137시간).
- **결과** (`output/eda/label_summary.csv`):
  - eligible 370,471시간, 양성 4,810시간 (**1.30%**). split별 양성 비율은 train 1.27%, validation 1.55%, test 1.18%다.
  - CF가 발생한 stay는 2,494개 (34.0%), 입실 시점부터 CF였던 stay는 별도로 셌다.
  - onset 시각 중앙값은 **입실 후 5시간**이고, onset의 28%가 입실 2시간 안에 일어났다. 쇼크 상태로 ICU에 오는 환자가 많다는 뜻이다.
- **민감도 분석:** 미래 8h 창에 판단 불가 시간이 하나라도 있으면 라벨을 버리는 실습식 규칙을 쓰면 양성 비율이 0.96%가 된다.

---

## 4. Task 2–4 구현 위치와 방법, 결과

### Task 2. 예측 — `src/tasks/task2_prediction.py`, `src/modeling/*`

**입력 (feature engineering).**
- **tabular (250개):** 12시간 창의 변수 41개(운반 수액 포함) 각각에 대해 last, mean, min, max, slope를 구했다. 여기에 측정 변수 24개의 측정 횟수, 입실 후 경과시간, 체중, static 18개를 더했다. 다중 해상도 요약은 Hyland 2020의 방식이다.
- **DL 시퀀스:** 12 step × 59 채널. 동적 변수 41개와 static 18개를 각 step에 붙였다. 값(train 표준화)에 측정 mask와 경과시간을 함께 넣었다.

**모델.**

| 모델 | 근거 | 설정 |
|---|---|---|
| Logistic regression (기준선) | PDF 필수 | train median 대입, 표준화, L2. C ∈ {0.001, 0.01, 0.1, 1}은 val AUPRC로 선택 (C = 0.001) |
| LightGBM | Hyland 2020 (GBM이 최고) | lr 0.03, leaves 63, val AUPRC early stopping (260 rounds) |
| LSTM | circEWS (Hyland 2020) | hidden 128, mask·경과시간 입력 |
| GRU-D | Che et al. 2018 (결측 패턴 직접 모델링) | hidden 64, 입력·은닉 decay |
| Transformer | Zerveas et al. 2021 | d 64, 8 heads, 3 layers, BatchNorm |

- DL은 AdamW(weight decay 1e-4), batch 512로 학습했다. val AUPRC early stopping을 쓰고 patience는 3이다.
- 학습률은 두 설정(lr 1e-3·dropout 낮음 vs lr 3e-4·dropout 높음)을 모델마다 돌려 val AUPRC가 높은 쪽을 골랐다. LSTM·GRU-D는 3e-4, Transformer는 1e-3이다. 모델당 하이퍼파라미터 탐색은 이 두 설정뿐이다.
- lightgbm과 torch는 같은 프로세스에서 libomp 충돌로 segfault가 나서, 별도 프로세스로 학습한다.

**평가.**
- test 전체 eligible 시점 51,590개에서 평가했다. 끝까지 발병하지 않는 stay도 포함한다. 양성은 607개(1.18%)다.
- 임계값은 validation에서 F1이 최대인 값으로 정하고 test에 그대로 적용했다.
- 95% CI는 **환자 단위 cluster bootstrap 1,000회**로 구했다. 같은 환자의 시점끼리 상관이 있기 때문이다.

| 모델 | AUROC [95% CI] | AUPRC [95% CI] | Recall [95% CI] | Precision [95% CI] |
|---|---|---|---|---|
| Logistic regression | 0.936 [0.910–0.956] | 0.327 [0.252–0.415] | 0.38 [0.30–0.46] | 0.39 [0.32–0.46] |
| **LightGBM** | **0.951 [0.932–0.965]** | **0.351 [0.287–0.420]** | **0.46 [0.38–0.54]** | 0.35 [0.29–0.42] |
| LSTM | 0.928 [0.903–0.948] | 0.251 [0.186–0.339] | 0.36 [0.28–0.44] | 0.30 [0.24–0.36] |
| GRU-D | 0.936 [0.913–0.955] | 0.302 [0.233–0.382] | 0.38 [0.30–0.45] | 0.36 [0.29–0.43] |
| Transformer | 0.909 [0.878–0.934] | 0.205 [0.146–0.278] | 0.32 [0.24–0.39] | 0.30 [0.23–0.37] |

(`output/prediction/metrics.csv`. 무작위 분류기의 AUPRC는 양성 비율인 0.012다. Brier·ECE도 같은 bootstrap CI로 저장했다. 예: LightGBM Brier 0.0092 [0.0072–0.0115], ECE 0.0033 [0.0016–0.0052].)

**이벤트 단위 평가 (Hyland 방식, 4h silencing, `alarm_metrics.csv`).**
- onset 직전 8시간 안에 예측 시점이 있었던 test onset은 179건이다.

| 모델 | event recall | 첫 경보가 ≥ 2h 전 | 첫 경보가 ≥ 4h 전 | 경보 precision | 경보/환자·일 |
|---|---|---|---|---|---|
| LR | 55% [48–62] | 22% [16–28] | 17% [12–22] | 0.40 [0.34–0.45] | 0.13 [0.11–0.16] |
| **LightGBM** | **69% [62–76]** | **27% [21–34]** | **21% [16–27]** | 0.37 [0.32–0.42] | 0.18 [0.15–0.22] |
| GRU-D | 58% [51–65] | 22% [16–28] | 17% [13–23] | 0.35 [0.30–0.41] | 0.16 [0.14–0.19] |

- **리드타임 해석:** 경보 → onset 리드타임 중앙값은 1시간이다. 첫 경보가 2시간 이상 앞선 발병은 27%, 4시간 이상 앞선 발병은 21%뿐이다.
  - 1시간이면 수액 반응성 평가, 동맥관 삽입, 승압제 준비 정도만 가능하다. 원인 교정에는 짧다.
  - 원인은 onset 절반이 입실 5시간 안에 일어나 앞쪽에 예측할 시간이 거의 없다는 점과, 위험 신호(lactate 상승)가 onset 직전에야 측정된다는 점이다.
  - 그래서 이 모델은 "몇 시간 전 조기 경보"보다 "lactate가 오른 환자 중 곧 쇼크로 넘어갈 환자를 골라 침상 재평가를 촉발하는 도구"로 쓰는 것이 맞다.

**해석과 검증.**

1. **누수 점검과 AUROC 0.951의 출처.**
   - LightGBM test AUROC 0.951은 CLAUDE.md의 경보 기준(≥ 0.95)에 걸린다. 그래서 원인을 따로 분해했다. Hyland 2020의 보고치는 0.94다.
   - **점검 1 (구조):** 라벨 전용 열·진단·사망·onset 열이 입력에 없는지 assert로 확인했다. 분할·fit·ffill 방향도 L1–L5 assert와 단위 테스트를 통과했다.
   - **점검 2 (시점):** 입실 후 12시간 이상 시점만 평가해도 LightGBM AUROC 0.937, AUPRC 0.219다 (`metrics_after_12h.csv`). 입실 직후 발병만으로는 설명되지 않는다.
   - **점검 3 (현재 상태별 층화, `metrics_by_current_state.csv`):** 2-state 정의에서 "정상"에는 기준 하나만 이미 충족한 시간이 섞여 있다.

     | 현재 상태 (test) | 시간 | 양성 (비율) | LightGBM AUROC | LightGBM AUPRC | LR AUPRC |
     |---|---|---|---|---|---|
     | 세 기준 모두 정상 | 35,813 | 44 (0.12%) | 0.934 [0.886–0.965] | 0.020 [0.008–0.063] | 0.013 |
     | lactate ≥ 2만 충족 | 1,427 | 399 (28.0%) | 0.720 [0.656–0.767] | 0.526 [0.453–0.610] | 0.511 |
     | MAP ≤ 65 또는 승압제만 | 14,350 | 164 (1.1%) | 0.915 [0.861–0.957] | 0.173 [0.081–0.317] | 0.247 |

   - **점검 4 (lactate feature 절제, `metrics_ablation_no_lactate.csv`):** lactate 관련 feature 6개(last·mean·min·max·slope·측정 횟수)를 모두 빼고 LightGBM을 다시 학습했다.
     - 전체 AUROC는 0.951에서 0.934 [0.909–0.954]로, AUPRC는 0.351에서 0.249로 떨어졌다.
     - 같은 상태 안에서는 거의 변하지 않았다. 완전 정상 시간 AUROC 0.939, lactate 고값 군 0.758이다.
   - **결론:** 높은 AUROC는 누수가 아니라 "lactate가 이미 높은 시간"을 알아보는 데서 나온다. test 양성의 66%(399/607)가 그 상태에 있다.
     - 같은 상태 안의 판별력은 더 낮다. lactate 고값 군 AUROC 0.72, 완전 정상 시간 AUPRC 0.020(기저 0.0012의 16배)이다.
     - 따라서 이 모델은 "고위험 상태에서 언제 넘어갈지 순위를 매기는 모델"이다. 완전히 정상인 환자에게서 8시간 뒤 쇼크를 예측하는 능력은 제한적이다.
     - 이 한계는 Hyland 3-state 정의(부분 충족 시간을 예측 대상에서 제외)를 쓰면 사라지지만, 이 데이터에서는 양성이 0.24%뿐이라 학습할 수 없었다 (3.2절).
2. **SHAP.**
   - 상위 변수: 경과시간 > lactate(last, 12h max) > FiO2 mean > SBP max > lactate mean > 체온 min > 나이.
   - lactate가 올라가고, 혈압이 낮아지고, 체온이 낮고, 산소 요구량(FiO2)이 늘수록 위험이 오른다. 임상적으로 타당한 방향이다.
   - LR에서도 **lactate 측정 횟수**가 상위 계수(7위, 양수)다. 임상의가 lactate를 자주 재는 행동 자체가 악화 신호라는 뜻이다. 이는 EHR의 검사 주문 패턴이 검사 값과 별개로 예후를 예측한다는 Agniel et al. 2018(BMJ)의 결과와 같다.
   - LR 계수는 서로 강하게 상관된 feature(같은 변수의 last·mean·max)가 나눠 가지므로 크기 순위만 참고한다.
3. **환자 1명 타임라인** (`pred_patient_timeline.png`).
   - 예시 환자는 고정 규칙으로 골랐다. 규칙: onset ≥ 24h인 test 환자 중 onset 전 8시간 최대 위험과 12시간 이전 최대 위험의 차이가 가장 큰 stay.
   - lactate가 오르면서 위험이 크게 올라 발병 전에 경보가 울렸다. MAP이 65 아래로 떨어지고 승압제가 시작되기 전이다.
4. **calibration** (`calibration.csv`, `pred_calibration.png`).
   - 보정 전 LightGBM은 위험을 과소 예측했다. 평균 예측 0.009, 실제 0.012였다.
   - validation으로 fit한 Platt·isotonic 보정 후 ECE가 0.0033에서 0.0021로 줄었다.
5. **subgroup** (`subgroup_metrics.csv`).
   - AUROC: 성별 0.93–0.96, 나이군 0.94–0.96, ICU 유형 0.93–0.99로 대체로 비슷했다.
   - 여성(0.934)이 남성(0.963)보다 조금 낮았다.
   - surgical/trauma ICU AUPRC(0.21)와 흑인 환자 AUPRC(0.20)가 낮다.
   - Hispanic군 AUROC 0.889는 n = 1,720으로 CI가 넓다 [0.75–0.98].
   - neuro ICU는 양성이 12개뿐이라 해석하지 않는다.
6. **DL이 LR보다 낮은 이유.**
   - 양성 3,382개의 중간 규모 tabular 데이터에서는 GBM이 강하다 (Hyland 2020도 GBM이 최고).
   - 12시간 창에서 lab은 대부분 1회 이하로 관측된다. 그래서 시퀀스 모델의 이점이 작다.
   - GRU-D가 DL 중 가장 좋았다(AUPRC 0.302). 결측을 직접 모델링하는 구조가 이 데이터에 맞는다는 뜻이다.

### Task 3. 표현형 — `src/tasks/task3_phenotyping.py`

두 가지 질문에 답했다.
- **3-1:** 순환부전 환자는 어떤 유형으로 나뉘는가. 타깃 질환 표현형이고, Task 4와 연결된다.
- **3-2:** 입실 첫날에 누가 위험한가. 입실 시점 위험 분류다.

모두 KMeans(Seymour et al. 2019 JAMA sepsis phenotypes와 같은 방법)를 쓴다. log 변환, train median 대입, train 표준화를 거쳐 train으로만 fit하고, val/test는 할당만 한다. k는 k ≥ 3 중 silhouette가 가장 높은 값이다. k = 2는 늘 silhouette가 가장 높지만 경증·중증 이분이라 임상 정보가 부족하다.

#### 3-1. 순환부전 환자 표현형 (onset 후 첫 12시간) — `output/phenotyping_cf/`

**설계.**
- **코호트:** 첫 onset이 있는 stay 중 onset 후 12시간 안에 관측이 6시간 이상인 2,491개.
- **입력:** 생리 변수 17개(활력 평균·최솟값, 검사 최악값, 소변 합) + 나이.
  - 처치 강도(승압제, 수액, 환기)는 입력에서 뺐다. 처치 차이를 결과로 비교하기 위해서다 (Task 4 연결).
  - GCS도 뺐다. 진정 상태에서는 신뢰할 수 없기 때문이다.
- **PDF 근거:** PDF가 예로 든 "the first 12 hours after condition onset"과 같은 창이다.
- **이름 붙이기:** 클러스터 중심 z값에 고정 규칙을 적용했다 (수작업 라벨 아님, `name_cf_phenotypes`).

**결과.**
- k = 4이고 silhouette는 train 0.121, validation 0.121, test 0.118이다.
- bootstrap ARI 중앙값은 0.77로, 같은 구조가 안정적으로 반복된다.

| 표현형 | 비율 | 생리 특징 (중앙값) | 원내 사망 | 12h 안 승압제 | NE-eq 최대 | 12h 소생 수액 |
|---|---|---|---|---|---|---|
| 경증·소변 보존 | 51% | lactate 2.9, MAP 73, 소변 1.0 L, cardio ICU 57% | 14% | 76% | 0.08 | 1.5 L |
| 심신(cardiorenal) 저혈압 | 24% | 74세, creatinine 2.5·BUN 50, 소변 0.33 L, 심부전 61% | 41% | 62% | 0.07 | 0.5 L |
| 간–응고장애 | 9% | bilirubin 9.9, 혈소판 66, Hb 8.1, 중증 간질환 72%, 54세 | 47% | 59% | 0.06 | 0.35 L |
| 중증 대사성 쇼크 | 15% | lactate 8.2, pH 7.16, HCO3 14, HR 100, P/F 119, 심정지 16% | 54% | 85% | 0.41 | 1.6 L |

**해석.**
- 같은 "순환부전" 진단 안에 생리와 예후가 전혀 다른 네 집단이 있다.
- 경증 군은 대부분 심장수술 후 일시적 저관류이고 사망률이 낮다.
- 심신 저혈압·간–응고장애 군은 lactate가 중간 정도인데도 사망률이 41–47%로 높다. 그런데 승압제와 수액은 오히려 적게 받았다. 이 차이가 Task 4에서 AI와 의사의 처치 차이로 다시 나타난다 (아래 표현형별 비교).

**임상 활용.**
1. onset 후 12시간 시점의 예후 분류. 간–응고장애·심신 저혈압 군은 lactate가 중간이어도 고위험으로 다룬다.
2. 처치 전략 개인화. 심신 저혈압(소변 감소, 심부전)에서는 수액 과부하에 주의하고 승압제를 일찍 쓰는 쪽을 검토한다. 중증 대사성 쇼크에서는 원인 교정(심정지 후, 패혈증)과 고용량 승압제 반응을 평가한다.
3. 임상시험 등록 대상 층화 (Seymour 2019가 제안한 활용 방식).

#### 3-2. 입실 시점 위험 분류 (ICU 입실 후 첫 24시간) — `output/phenotyping/`

**설계.**
- **코호트:** 관측이 12시간 이상인 7,191 stay (149개 제외).
- **입력:** 첫 24시간 요약 21개 + 나이.
  - 72시간 창을 쓰지 않은 이유: 재원 중앙값이 71.5시간이라 절반 가까운 stay를 잃는다.
- **주의:** 입력에 처치 강도(NE-eq, 수액, 환기 비율)와 GCS 운동 점수가 들어 있다. 그래서 군집이 환자 상태뿐 아니라 **진료 행동**도 반영한다.
  - 생리 변수만으로 다시 묶으면 주 결과와의 ARI가 0.35다 (`run_info.json`). 군집 구조의 상당 부분이 처치에서 온다는 뜻이다.
  - 특히 P3의 "GCS 운동 1"은 진정 상태의 값이라 신경학적 손상으로 해석하면 안 된다.

**결과.**
- k = 5이고 silhouette는 train 0.085, validation 0.087, test 0.095다. Seymour 2019도 임상 표현형은 연속적으로 겹친다고 보고했다.
- 안정성: bootstrap ARI 0.85, seed ARI 0.55, test 데이터로 따로 fit했을 때의 ARI 0.57.

| 표현형 | 비율 | 특징 (첫 24h) | 원내 사망 | 입원 중 CF | 24h 이후 새 CF |
|---|---|---|---|---|---|
| P1 경증 | 27% | MAP 높음(평균 85), 비환기, 검사 정상, 비교적 젊음 | 8.8% | 12% | 6.7% |
| P2 고령·신기능 저하 | 27% | 73세, creatinine 2.0, 신질환 56%, 저혈압 경향 | 19.1% | 25% | 8.9% |
| P3 심장수술 후 환기 | 32% | cardio ICU 52%, 환기 71% 시간, 진정(GCS 운동 1), 소생 수액 2.1 L | 10.3% | 42% | 5.6% |
| P4 간부전 | 6% | bilirubin 8.7, 혈소판 63, 중증 간질환 73%, 55세 | 36.9% | 57% | 18.7% |
| P5 쇼크 | 9% | lactate 6.3, NE-eq 0.43, pH 7.18, 환기, 소생 수액 2.8 L, 심정지 13% | 42.5% | 93% | 31.1% |

**임상 활용.**
1. 입실 24시간 시점에 P4·P5를 고강도 모니터링 대상으로 지정한다. 원내 사망은 37–43%, 24시간 이후 새 CF는 19–31%다. 이 군에서는 Task 2 경보 임계값을 낮출 수 있다.
2. P3는 CF가 흔하지만(42%) 사망이 낮다. 수술 후 일시적 저관류를 과잉 치료하지 않게 하는 근거가 된다.
3. 입실 시점 분류(3-2)로 고위험군을 고르고, 순환부전이 생기면 onset 표현형(3-1)으로 처치 방향을 정하는 2단계 사용을 제안한다.

### Task 4. 치료 정책 — `src/tasks/task4_policy.py`

**MDP 정의** (Komorowski et al. 2018 "AI Clinician" 설계를 이 코호트에 맞춤)

| 요소 | 정의 |
|---|---|
| 코호트 | 첫 CF onset이 있는 stay, 입원당 1개, 사망 기록 충돌 제외 → 2,334개 궤적, 27,572 transition (train 19,059). 원내 사망 28.4% |
| decision interval | 4시간. 창은 [onset − 4h, onset + 48h] ∩ ICU 재원 |
| state | 4h 블록 임상 변수 20개(활력 평균, 검사 최근값, 소변 합, 환기, shock index)의 KMeans 100개 (train fit) + terminal 2개 (생존, 사망) |
| action | 4h **소생 수액** 총량 5 bin × 4h NE-eq 최대 5 bin = 25. bin 0 = 무투여. 경계는 train 비영 값 사분위: 수액 26 / 126 / 520 mL, NE-eq 0.057 / 0.13 / 0.287 mcg/kg/min. 약물 희석·운반 수액은 action에서 제외 (2.1절) |
| reward | 마지막 transition에서 원내 생존 +100, 사망 −100. 중간 보상 0 |
| terminal | 생존·사망 흡수 상태 |
| discount | γ = 0.99 |

**풀이.**
- train transition 빈도로 P(s′|s, a)를 추정하고 policy iteration으로 풀었다.
- train에서 5회 이상 관측된 (state, action)만 허용했다 (1,053쌍). 관측되지 않은 처치로 외삽하는 것을 막기 위해서다 (Gottesman 2019).

**결과.**
- **운반 수액 검증 (리뷰 반영).** 처음 분석은 전체 IV 수액을 썼다. 그때 "의사는 승압제를 쓸 때 거의 항상 수액을 함께 줬다(수액 0 + 승압제 > 0 칸 0%)"는 결과가 나왔다. 승압제와 시작·끝 시각이 같은 crystalloid 행을 확인했더니 29.5%가 승압제 운반 수액(주로 NaCl·D5W, 중앙값 13 mL)이었다. 소생 수액만 쓰자 그 칸은 16.7%가 되어 착시가 사라졌다. 아래는 모두 소생 수액 기준이다.
- **action 분포** (`rl_action_heatmaps.png`, validation·test):
  - 의사의 가장 흔한 결정은 수액도 승압제도 없음(24.5%)이다.
  - AI는 이 상태 대부분에서 소량 수액(26–126 mL/4h)을 권했다 (수액 bin 1 + 승압제 0: 의사 5.0% → AI 21.2%).
  - 대량 수액 + 고용량 승압제 조합(bin 3–4 × 3–4)은 의사 10.8%, AI 8.6%다.
- **의사와의 일치율 (test):** 정확한 action 5.3%, 승압제 bin 34.6%, 수액 bin 17.7%.
- **중증도별 처치** (`rl_actions_by_severity.png`): lactate가 오를수록 AI는 수액에서 승압제로 옮겨 갔다.
  - lactate 최고 사분위: 승압제 bin 의사 2.0 → AI 2.3, 수액 bin 의사 1.8 → AI 1.65.
  - lactate 최저 사분위: AI가 수액을 더 권했다 (1.25 → 1.6).
  - "중증 쇼크에서는 수액보다 승압제를 일찍"이라는 SSC 2021 방향과 맞다.
- **순환부전 표현형별 비교** (`rl_policy_by_phenotype.png`, `policy_by_cf_phenotype.csv`, validation·test 713개 궤적):

| 표현형 (Task 3-1) | 궤적 | 원내 사망 | 승압제 bin 의사 → AI | 수액 bin 의사 → AI |
|---|---|---|---|---|
| 경증·소변 보존 | 375 | 13% | 0.93 → 0.99 | 1.43 → 1.63 |
| 심신 저혈압 | 176 | 43% | 1.40 → 1.82 | 1.41 → 1.75 |
| 간–응고장애 | 60 | 52% | 1.34 → 1.77 | 1.47 → 1.02 |
| 중증 대사성 쇼크 | 102 | 42% | 2.33 → 2.33 | 1.85 → 1.56 |

  - 이 표의 사망률은 validation·test 713개 궤적 기준이라, 3-1절의 전체 2,491 stay 기준(중증 대사성 54%, 간–응고장애 47%)과 다르다. 작은 군(간–응고장애 60명)일수록 흔들린다.
  - AI와 의사의 차이는 고위험 두 군(심신 저혈압, 간–응고장애)에서 가장 컸다. 두 군 모두에서 AI는 승압제를 더 권했다.
  - 간–응고장애에서는 수액을 줄였다. 간부전의 혈관확장성 쇼크에 승압제를 우선한다는 관점과 맞는다.
  - 심신 저혈압(심부전 61%, 소변 감소)에서 수액을 늘린 권고는 수액 과부하 위험이 있어 임상적으로 의심스럽다. 전문가 검토가 필요한 지점이다.
- **용량 차이와 사망률** (`rl_dose_difference_mortality.png`):
  - 승압제는 실제 용량이 AI 권고보다 약간 많은 환자(차이 ≈ +0.02)에서 사망률이 10%로 가장 낮았고, 크게 벗어날수록 높아지는 **U-curve**다 (권고보다 많이 받으면 48%). Komorowski 2018과 같은 모양이다.
  - 수액은 권고보다 100–300 mL 더 받은 환자에서 가장 낮았다(17–21%).
  - 두 곡선 모두 중증일수록 많이 받는 교란을 받는다. "정책이 중증도와 어긋나지 않는다" 정도로만 읽어야 한다.
- **off-policy 평가** (`rl_ope.png`, `ope_wis.csv`):

| 정책 | WIS [95% CI] | ESS | WDR [95% CI] |
|---|---|---|---|
| 의사 (관측 return) | 37.1 [28.2, 45.4] | 328 | — |
| AI 정책 (ε = 0.01) | 88.6 [56.2, 98.0] | 1.0 | 104.6 [92.6, 164.9] |
| AI 10% + 의사 90% | 88.6 [−87.5, 88.6] | 1.0 | −0.5 [−104.6, 61.8] |
| softmax AI (τ = 5) | 82.1 [−44.4, 88.6] | 1.4 | 71.4 [−66.5, 86.8] |
| softmax AI (τ = 20) | 86.3 [41.5, 88.6] | 2.7 | 66.9 [31.1, 91.8] |
| 무작위 지원 action | 84.3 [11.9, 88.1] | 1.8 | 70.9 [17.4, 95.9] |
| AI 정책 (모델 기반 V) | 94.8 | — | — |
| 의사 정책 (모델 기반 V) | 38.5 | — | — |

  - **유효 표본 수(ESS)가 1**이다. 13단계 궤적에서 결정적 정책과 의사 행동이 겹치는 궤적이 사실상 하나라, WIS 값이 그 한 궤적의 생존 여부로 정해진다. 그래서 거의 모든 정책이 88.6이라는 같은 값을 받는다.
  - WDR은 이론상 최댓값(+100)을 넘는 값(104.6)을 냈다. 모델 기반 control variate가 불안정하다는 신호다.
  - 조교 시연에서 개선안으로 언급된 확률적(softmax) 정책, π(a|s) ∝ exp(Q(s,a)/τ)도 평가했다. τ = 20에서도 ESS는 2.7에 그쳤다. 평가의 한계는 정책 모양이 아니라, 13단계 궤적과 328명이라는 데이터 크기에서 온다.
  - 실습 시연(mini 데이터)의 MDP도 의사보다 적은 용량을 골랐다. 그래서 AI가 수액을 덜 권하는 경향은 데이터가 아니라 방법(교란, 생존 보상만 있는 설계)에서 올 수 있다.
  - **그래서 "AI 정책이 의사보다 낫다"고 주장하지 않는다.** 이 평가는 "이 데이터로는 판단할 수 없다"는 결론을 준다.
- **보상 설계 민감도** (`reward_sensitivity.csv`): 종료 보상(±100)에 Raghu et al. 2017 형식의 중간 보상을 더했다. 중간 보상은 lactate 감소와 MAP ≥ 65 회복에 주어진다 (`shaped_rewards`).
  - 학습된 정책의 행동 중 **90%가 바뀌었다** (같은 행동 10.4%).
  - 평균 권고 용량은 승압제 bin 1.46 → 1.95, 수액 bin 1.60 → 2.49로 크게 올랐다. 의사는 각각 1.29, 1.49다.
  - Jeter et al. 2019가 AI Clinician에 대해 지적한 문제를 그대로 확인한 결과다. 장기 결과(사망)만 보상으로 쓰면 용량과 혈압의 단기 관계를 배우지 못하고, 보상을 조금 바꾸면 권고가 크게 달라진다. 정책은 보상 설계에 견고하지 않다.

**임상적 타당성.**
- 중증도(lactate)가 오를수록 수액보다 승압제를 늘리는 AI의 방향은 SSC 2021 가이드라인과 같은 쪽이다. 이 가이드라인은 MAP 65 유지를 위해 승압제를 조기에 쓰고, 초기 소생 이후 수액 과부하를 피하라고 권고한다. CLOVERS(2023)·CLASSIC(2022) 시험은 제한적 수액 전략이 자유 수액 전략과 비교해 해가 없음을 보였다.
- 간–응고장애 군에서 수액을 줄이고 승압제를 늘린 권고도 생리적으로 설명된다.
- 반면 심부전이 많은 심신 저혈압 군에서 수액을 늘린 권고는 타당성이 낮다.
- 경증 환자에게 "무처치 대신 소량 수액"을 권한 것은 임상적 의미가 작다(4시간에 26–126 mL).

**한계.**
1. **적응증에 의한 교란 (confounding by indication).** 중증 환자가 더 많은 치료를 받는다. 수액 곡선의 단조 감소는 "수액이 생명을 살린다"가 아니라 "덜 아픈 환자가 적게 받았다"를 반영할 수 있다. state 100개로는 중증도를 완전히 보정할 수 없다.
2. **OPE의 높은 분산.** ESS가 1이고, WDR은 범위를 벗어난 값을 냈다. 더 짧은 horizon, 행동 정책 추정 개선(kNN 기반 behavior policy), 처치 시점 단위의 국소 평가가 다음 단계다.
3. **보상 설계.** 원내 사망 하나뿐인 보상은 희소하고, 용량–혈압 관계를 배우지 못한다 (Jeter et al. 2019). 중간 보상을 넣으면 행동의 90%가 바뀌어 정책이 보상 설계에 견고하지 않다.
4. **단일 기관, 후향 데이터.** MIMIC 계열이라 처치 관행이 한 기관에 묶여 있다.
5. **행동 공간의 단순화.** 4시간 총량·최대값만 다룬다. 강심제, 수혈, 승압제 종류는 따로 다루지 않는다.
6. **관측되지 않은 처치는 평가할 수 없다.** 지원 action 제한 때문에 데이터에 없는 대담한 처치는 추천하지 못하는데, 이는 의도된 보수성이다.

**임상 적용 전에 필요한 근거.**
1. 다른 기관 데이터(eICU, HiRID 등)에서 외부 검증
2. 중환자 전문의가 권고 사례를 검토 (어떤 상태에서 왜 다른 권고를 했는지)
3. 정책 권고의 불확실성 정량화와 "확신이 없으면 의사 판단 유지" 규칙
4. 전향적 silent deployment(권고만 기록하고 개입하지 않음)
5. 무작위 임상시험 (Komorowski 이후 AI Clinician도 같은 단계를 요구받음)

---

## 5. 하지 않은 것과 계획에서 바뀐 것

**실습 코드 기본값에서 바꾼 것.** 주제는 수업 예시와 같으므로, 실습 기본값을 그대로 쓰지 않고 데이터로 검증해 바꿨다.

| 항목 | 실습 기본값 | 우리 선택 | 이유 |
|---|---|---|---|
| 판단 불가 상태 | 결측이면 "없음"으로 간주 (`assume_condition_absent`) | 판단 불가로 두고 라벨 규칙 조정 | 결측은 정상이 아니다 |
| SOFA | 결측 성분 0점 (`missing_component_score: 0`) | SOFA 대신 성분 변수 직접 사용 | 같은 이유 |
| 정규화·대입 | 사전학습 scaler (`outputs/pretrained_model`) | train에서만 fit | test 정보 누수 방지 |
| 수액 | 기록 그대로 합산 | 운반 수액 분리 (crystalloid 행의 88%) | 데이터에서 발견 (2.1절) |
| 경보 억제 | 1시간 | 4시간 | 1시간 grid에서 1시간 억제는 효과가 없다 |
| 딥러닝 학습 | 3 epoch (시연용) | 최대 15 epoch, 검증 AUPRC 조기 종료 | 시연 설정은 학습 부족 |
| 성능 해석 | lactate 상위 = 그럴듯함 (조교 시연) | 현재 상태별 층화, lactate 절제 실험 | 성능의 출처 확인 |
| 표현형 기준 시점 | 입실 72시간 또는 시간별 | 발병 후 12시간, 순환부전 환자만 | Task 3과 Task 4를 잇기 위해 |
| MDP 상태 | 64개 (mini 데이터) | 100개 | train 전이 19,059개, 상태당 약 190개 |
| 정책 평가 | WIS | WIS + WDR + softmax 정책 + 보상 민감도 + 표현형별 비교 | ESS ≈ 1 문제를 여러 방향에서 확인 |

- **라벨 정의:** 계획 스펙(§11 Q4)은 Hyland 3-state를 주 분석으로 제안했지만, 실제 데이터에서 양성 0.24%라 2-state를 주 분석으로 바꾸고 3-state는 민감도 분석으로 남겼다 (3.2절).
- **실습 코드의 DPSOM / T-DPSOM (Task 3), Dueling DDQN (Task 4)은 돌리지 않았다.** PDF 요구사항(클러스터링 1개 이상, MDP 풀이 알고리즘 자유)은 KMeans와 policy iteration으로 충족한다. 시간은 지원 action 제한, WDR, 층화 분석처럼 결과 해석의 신뢰도를 높이는 쪽에 썼다.
- **DL 하이퍼파라미터 탐색:** 모델당 두 설정만 비교했다.
- **리뷰 반영 (11/21):**
  - 순환부전 코호트 표현형(3-1)을 추가했다.
  - 운반 수액을 분리하고 Task 4를 재분석했다. 이전의 "AI가 수액을 덜 준다"는 해석은 철회했다.
  - 리드타임별 event recall, lactate 절제 실험, 보상 민감도를 추가했다.
  - 입실 표현형의 진료 행동 반영을 명시했고, EDA 요약 표와 참고문헌을 보강했다.
- **제출일:** 12/15로 확정됐다.

## 6. 재현성

- **seed:** 383 (분할, 모델, KMeans, bootstrap).
- **환경:** `pyproject.toml` + `uv.lock` (Python 3.12). LightGBM에는 Homebrew libomp가 필요하다.
- **notebook:** `notebook.ipynb`는 캐시 유무와 관계없이 위에서 아래로 한 번에 실행된다. 캐시가 없으면 모두 다시 학습한다.
- **같은 근거가 있는 곳:**
  - `config/*.yaml`의 모든 규칙
  - `docs/decisions.md`의 결정 표
  - `docs/superpowers/specs/2026-11-21-hse-circulatory-failure-pipeline-spec.html`의 설계 스펙 (경계 계약, leakage 불변식)

## 참고 문헌

- Vincent JL, De Backer D. Circulatory shock. *N Engl J Med* 2013;369:1726–34.

- Hyland SL, et al. Early prediction of circulatory failure in the intensive care unit using machine learning. *Nat Med* 2020.
- Komorowski M, et al. The Artificial Intelligence Clinician learns optimal treatment strategies for sepsis in intensive care. *Nat Med* 2018.
- Gottesman O, et al. Guidelines for reinforcement learning in healthcare. *Nat Med* 2019.
- Raghu A, et al. Deep reinforcement learning for sepsis treatment. *NeurIPS ML4H* 2017.
- Seymour CW, et al. Derivation, validation, and potential treatment implications of novel clinical phenotypes for sepsis. *JAMA* 2019.
- Che Z, et al. Recurrent neural networks for multivariate time series with missing values (GRU-D). *Sci Rep* 2018.
- Zerveas G, et al. A transformer-based framework for multivariate time series representation learning. *KDD* 2021.
- Tomašev N, et al. A clinically applicable approach to continuous prediction of future acute kidney injury. *Nature* 2019.
- Singer M, et al. The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3). *JAMA* 2016.
- Vincent JL, et al. The SOFA score. *Intensive Care Med* 1996.
- Goradia S, et al. Vasopressor dose equivalence: a scoping review and suggested formula. *J Crit Care* 2021.
- Harutyunyan H, et al. Multitask learning and benchmarking with clinical time series data. *Sci Data* 2019.
- Evans L, et al. Surviving Sepsis Campaign: international guidelines 2021. *Crit Care Med* 2021.
- Lundberg SM, et al. From local explanations to global understanding with explainable AI for trees. *Nat Mach Intell* 2020.
- Van Calster B, et al. Calibration: the Achilles heel of predictive analytics. *BMC Med* 2019.
- Charlson ME, et al. A new method of classifying prognostic comorbidity. *J Chronic Dis* 1987.
- Jeter R, et al. Does the "Artificial Intelligence Clinician" learn optimal treatment strategies for sepsis in intensive care? *arXiv:1902.03271* 2019.
- Agniel D, Kohane IS, Weber GM. Biases in electronic health record data due to processes within the healthcare system: retrospective observational study. *BMJ* 2018.
- Saito T, Rehmsmeier M. The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLoS One* 2015.
- Thomas PS, Theocharous G, Ghavamzadeh M. High-confidence off-policy evaluation. *AAAI* 2015.
- Thomas PS, Brunskill E. Data-efficient off-policy policy evaluation for reinforcement learning. *ICML* 2016.
- Hennig C. Cluster-wise assessment of cluster stability. *Comput Stat Data Anal* 2007.
- Allgöwer M, Burri C. "Schockindex". *Dtsch Med Wochenschr* 1967.
- Shapiro NI, et al. (CLOVERS). Early restrictive or liberal fluid management for sepsis-induced hypotension. *N Engl J Med* 2023.
- Meyhoff TS, et al. (CLASSIC). Restriction of intravenous fluid in ICU patients with septic shock. *N Engl J Med* 2022.
- KDIGO Acute Kidney Injury Work Group. KDIGO clinical practice guideline for acute kidney injury. *Kidney Int Suppl* 2012.
