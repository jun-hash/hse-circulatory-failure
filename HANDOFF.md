# HANDOFF: HSE Final Project

## 목표
EHR 데이터(docs/data_profile.md)로 타깃 질환 하나를 골라 4개 Task를 하나의 파이프라인으로 수행하고, 제출용 코드 zip, report.md, notebook.ipynb, 영어 발표용 그림을 만든다. 성적 목표는 A+. 판단 기준은 "요구사항 100% 충족 + 모든 결정에 근거 + leakage 없는 평가 + 깊은 해석"이다.

## 읽을 순서
1. docs/final_project-guideline.pdf, docs/final_project-detailed_instructions.pdf (요구사항 원문)
2. docs/lecture-note-1111.md (교수 구두 설명, PDF에 없는 규칙 포함)
3. docs/data_profile.md (이미 측정한 데이터 규모와 item 커버리지)
4. practice_reference/ (src/, config/, practice_mini.ipynb). 모델, 학습, 평가 로직은 최대한 재사용
5. docs/Article7 (circulatory failure 정의), docs/Article6 (AKI), docs/practice_slides.pdf

## 확정된 결정 (바꾸려면 먼저 물어볼 것)
- 타깃: **circulatory failure** (Hyland et al., 2020, Nat Med = docs/Article7). lactate >= 2 mmol/L 이면서 (MAP <= 65 mmHg 또는 승압제 투여). 1h grid에 맞춘 변형은 근거와 함께 기록
- grid 1h, lookback 12h, horizon 8h, incident only (practice 설정과 동일하게 시작)
- 분할: subject_id 기준 70/15/15, seed 383. 새로 생성(practice의 patient_splits.csv는 mini 데이터용이라 사용 금지)
- 레포 구조: config/ dataset/ output/ src/ notebook.ipynb requirements.txt(또는 pyproject.toml+uv.lock) report.md
- 환경: Mac 로컬. torch device는 mps 우선, 안 되면 cpu. 무거운 학습 전에 max_patients로 스모크 테스트

## 열린 결정 (Phase 1에서 제안하고 승인받을 것)
- 최종 concept 25개 이상 목록과 itemid 매핑
- concept별 outlier 범위, forward-fill 유지시간
- phenotyping 단위(admission_72h 정적 vs hourly 동적)와 모델
- MDP state 수

## Phases
각 Phase가 끝나면 멈추고 "숫자 요약 + 그림 경로 + docs/decisions.md에 추가된 줄"을 보고한다.

### Phase 0. 환경과 스모크 테스트
- practice_reference/requirements.txt 기준으로 환경 구성
- practice 코드를 src/로 옮기고, io를 새 테이블 이름/스키마에 맞게 어댑터로 수정
- 완료 조건: 6개 테이블 로드(observation은 itemid 필터 읽기), 테이블별 행 수가 data_profile.md와 일치

### Phase 1. Concept 매핑 (가장 중요한 게이트)
- d_items label/description 검색으로 concept 후보 30개 이상 추출
- 산출물: output/concept_candidates.csv (concept, table, itemid, label, unit 분포, rows, stays, value p1/p50/p99, 추천 병합/선택, 근거 논문)
- 조건: 25개 이상, static/observation/input/output/procedure 각 1개 이상
- 승압제는 NE-equivalent 환산(Komorowski 2018 등), 소변은 irrigant 차감
- 완료 조건: 내가 목록을 승인. 승인 전에는 Phase 2 코드를 확정하지 말 것

### Phase 2. 정제, EDA, 시계열
- 정제: outlier(set_missing, 범위는 문헌 근거), 중복(exact drop, 충돌 시 규칙), 시간 오류(charttime이 입퇴원 밖, reversed interval), 불일치(SBP < DBP 등), input은 rate 기준 outlier와 record_type(order vs administration), unknown_time, is_instant 반영
- EDA: concept별 기술통계(비율, min, max, median, IQR, mean, std), 결측률, 측정 빈도/간격, 분포 그림
- 정제 단계별 레코드 수 waterfall 표
- 1h grid 생성, forward-fill 규칙 적용
- 산출물: output/eda/*.csv, output/figures/eda_*.png, output/grid.parquet

### Phase 3. 라벨
- onset 정의, incident only, eligible prediction time, horizon 8h
- 산출물: stay 단위와 time-point 단위 positive 비율, onset 시점 분포 그림
- 사망 라벨: death_adm 사용, death_record_conflict 처리 규칙 명시
- 완료 조건: 내가 positive 비율과 onset 분포를 확인

### Phase 4. 예측
- 모델: LR(baseline), LightGBM, LSTM, GRU-D, Transformer (DL은 최소 1개 필수, 3개 다 되면 좋음)
- 평가: test set 전체(끝까지 발병하지 않는 stay 포함), AUROC, AUPRC, recall, precision, 모두 bootstrap 95% CI
- event-level recall과 alarm precision (Hyland 방식, practice alarm 설정 재사용)
- calibration: reliability diagram, Brier, ECE, isotonic/Platt 전후
- subgroup: gender, age 구간, icu_type, admission_type, race
- 해석: LightGBM SHAP global + 환자 1명 timeline, LR 계수
- 산출물: output/prediction/metrics.csv, figures

### Phase 5. Phenotyping
- 기본: KMeans. 시간이 되면 practice의 DPSOM/T-DPSOM 중 하나 추가
- k 선택: silhouette + elbow + 임상 해석 가능성
- 보고: silhouette, 클러스터별 환자/시점 비율, 클러스터별 특성 표(사망률, MAP, lactate, 승압제, SOFA 등), stability(bootstrap/seed ARI)
- 임상 활용 방안 3줄
- 동적(hourly) 클러스터링을 하면 Task 4 state와 연결 가능

### Phase 6. 치료 정책 (MDP)
- practice의 tabular MDP 재사용: state = time-point KMeans 클러스터(+ 생존/사망 terminal), action = 수액 5 bin x NE-equivalent 5 bin, step 4h, gamma 0.99, terminal ±100, minimum_action_count로 support 적은 action 제외
- 풀이: transition 추정 후 policy iteration. 여유 있으면 DQN 비교
- 평가: action 분포 heatmap(의사 vs 정책), 일치율, WIS/WDR(CI 포함), 용량 차이별 사망률 U-curve
- report용 논의 초안: 임상적 타당성, 한계(confounding by indication, OPE 분산, 단일기관, reward 설계), 추가로 필요한 근거(external validation, clinician review, prospective/RCT)

### Phase 7. 제출 패키지
- report.md: (1) config/output/src 하위 구조 설명 (2) 전처리 방식과 이유 (3) 타깃 질환 선택과 라벨링 (4) Task 2~4 구현 위치와 방법. docs/decisions.md를 근거 표로 포함
- notebook.ipynb: 전처리와 실험 시연, 처음부터 끝까지 재실행 확인
- requirements.txt 또는 uv.lock
- output/figures/slides/: 발표용 그림(영어), 15분 구성 기준(타깃 1.5분, 데이터 2분, 예측 4.5분, 표현형 3분, MDP 3분, 결론 1분)
- submission.zip: dataset/ parquet과 practice_reference/ 제외(포함 여부는 조교 확인 후 결정)

## A+ 체크리스트 (모든 Phase에서 확인)
- [ ] concept 25개 이상, 5개 테이블 각 1개 이상, 각 concept에 문헌 근거
- [ ] 모든 전처리 규칙이 config에 있고 report에 근거가 있음
- [ ] subject 단위 분할, train-only fit, onset 이후 시점 제외 (leakage 점검 결과를 report에 명시)
- [ ] positive 비율 보고, 비발병 환자 포함 평가
- [ ] 3개 이상 모델 x 4개 지표 + CI
- [ ] calibration, subgroup, interpretability
- [ ] silhouette, 클러스터 비율, 특성, k 근거, stability, 임상 활용
- [ ] MDP 6요소 정의, action 분포, 의사 비교, OPE, 한계와 추가 근거
- [ ] notebook 한 번에 재실행, report 4개 항목
