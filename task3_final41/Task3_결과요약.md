# HSE Task 3 전체 실행 결과

입력은 HSE_Task1의 grid, labels, static, patient_splits다. 순환부전 첫 발생이 있는 ICU stay 2,494건 중 발생 후 12시간 창에 6칸 이상 기록이 있는 2,491건을 분석했다. 독립 검증(`task3_checks.py`) 12개 항목과 단위 테스트 9개를 모두 통과했다.

| 항목 | 결과 |
|---|---:|
| 분석 stay (train / validation / test) | 2,491 (1,738 / 409 / 344) |
| 입력 | onset 후 12시간 생리 변수 17개 + 나이 |
| 모델 | K-means, train fit · val/test 배정 |
| 선택한 k | 4 (분석 전 고정 규칙) |
| Silhouette (train / validation / test) | 0.115 / 0.116 / 0.110 |
| Bootstrap ARI 중앙값 (하위 10%) | 0.78 (0.47) |
| validation / test 독립 재학습 ARI | 0.42 / 0.49 |

## 네 가지 유형

| 유형 | 비율 | 원내 사망률 (95% CI) | 시험셋 사망률 | 주요 특징 (중앙값) |
|---|---:|---:|---:|---|
| P1 Mild, preserved organ function | 50.2% | 13.5% (12–15) | 13.0% (n=178) | 크레아티닌 0.9, 소변 108 mL/h, 심장계 ICU 56.4% |
| P2 Renal-dysfunction hypotension | 25.0% | 40.5% (37–44) | 41.7% (n=85) | 크레아티닌 2.4, BUN 48, 나이 74, 신장질환 58.4%, 심부전 61.7% |
| P3 Liver-coagulopathy | 9.2% | 47.1% (41–54) | 62.9% (n=36) | 빌리루빈 9.9, 혈소판 67.5, 나이 54, 중증 간질환 70.2% |
| P4 Severe metabolic shock | 15.7% | 53.0% (48–58) | 53.3% (n=45) | 젖산 8, pH 7.16, 중탄산 14, 승압제 84.4% |

기저질환과 ICU 유형은 입력에 넣지 않았다. 표의 모든 변수는 유형 간 차이가 p < 0.001이다(`results/phenotype_characteristics.csv`).

## 군집 수

k = 2–8을 비교했다. 규칙은 k ≥ 3, 가장 작은 군집 ≥ 5%, bootstrap ARI 중앙값 ≥ 0.75이며, 통과한 k 중 silhouette가 가장 높은 값을 고른다. k = 3, 4, 5가 통과했고 silhouette는 각각 0.111, 0.115, 0.100여서 k = 4를 골랐다. k = 2는 silhouette 0.149로 가장 높지만 규칙상 제외했고, k ≥ 6은 안정성이 0.66 이하로 떨어졌다.

## 안정성과 견고성

유형별 Jaccard(1 = 같은 환자 집합)로 어떤 유형이 재현되는지 봤다. 표는 `results/sensitivity_analyses.csv`, 그림은 `figures/fig6_robustness.png`.

| 분석 | P1 | P2 | P3 | P4 | ARI |
|---|---:|---:|---:|---:|---:|
| Bootstrap refit, median of 50 | 0.88 | 0.75 | 0.85 | 0.85 | 0.78 |
| Drop features >40% missing (bilirubin_max) | 0.67 | 0.62 | 0.16 | 0.76 | 0.50 |
| Without age | 0.78 | 0.43 | 0.30 | 0.74 | 0.56 |
| Gaussian mixture (diag) instead of K-means | 0.53 | 0.27 | 0.38 | 0.61 | 0.27 |
| Drop correlated duplicates (MAP min, BUN, HCO3) | 0.54 | 0.23 | 0.75 | 0.68 | 0.33 |
| Early window: 3 h up to onset (no post-onset data) | 0.57 | 0.34 | 0.21 | 0.40 | 0.27 |
| K-means with k = 3 (vs. chosen k = 4) | 0.92 | 0.66 | 0.21 | 0.85 | 0.77 |
| K-means with k = 5 (vs. chosen k = 4) | 0.72 | 0.78 | 0.95 | 0.78 | 0.62 |

- P1과 P4는 변수·모델·k를 바꿔도 대체로 유지된다.
- P3는 빌리루빈이 정의하는 하위군이다. 빌리루빈을 빼면 사라지고, k = 3에서는 대부분 P2와 합쳐진다(`results/crosstab_k4_vs_k3.csv`). k = 5에서는 그대로 남는다.
- 발생 전 3시간 자료만 쓰면 전체 ARI가 0.27로 낮다. 사망률 차이는 남지만 P3는 나타나지 않는다. 유형 분류에는 발생 후 몇 시간의 검사 결과가 필요하다.

## 해석

silhouette가 약 0.11이라 유형 사이 경계는 연속적이다. 서로 다른 질환이 아니라 위험 스펙트럼 위의 대표 유형으로 해석한다. 사망률이 높은 P2·P3는 승압제와 수액을 오히려 덜 받았고, P4는 가장 많이 받았다. 이 차이는 관찰 자료라 인과적으로 해석할 수 없으며, Task 4에서 정책을 유형별로 평가하는 근거로 쓴다.

## 파일 안내

- `data/phenotype_assignments.csv`: stay별 split, onset, phenotype_id(1–4), 유형 이름, 조기 창 유형. Task 4에서 stay_id로 결합한다.
- `data/phenotype_features.csv`: 입력 변수 원값과 z값, 비교용 치료·결과 변수.
- `results/run_info.json`: 발표 자료의 모든 숫자가 이 파일에서 나온다. `results/validation.json`: 독립 검증 결과.
- `results/preprocessing_train_stats.json`: train으로 계산한 대입값·평균·표준편차. 새 환자를 배정할 때 쓴다.
- 사망률은 사망 기록이 서로 모순되는 stay 18건을 제외했다.
