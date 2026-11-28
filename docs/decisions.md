# Decisions

모든 설계 결정과 근거. 형식: 결정 / 선택 / 근거(논문 또는 데이터) / 대안. 숫자는 output/ 아래 csv에서 나온 값.

| 결정 | 선택 | 근거(논문 또는 데이터) | 대안 |
|---|---|---|---|
| 타깃 질환 | circulatory failure | Hyland et al. 2020, Nat Med (docs/Article7); 실습 코드 재사용 가능; Task 4 수액 x 승압제 MDP와 연결 | AKI (KDIGO, docs/Article6) |
| CF 정의 | lactate ≥ 2 mmol/L 이면서 (MAP ≤ 65 mmHg 또는 승압제·강심제 투여) | Hyland 2020 Methods "Circulatory state annotation"; Sepsis-3 septic shock 기준(Singer 2016)과 같은 축 | Sepsis-3 shock (lactate > 2 + 승압제만) |
| 1h grid 변형: 승압제 | 1시간 칸 중 ≥ 30분 활성 | 원문 45분 창 중 30분(2/3) 조건의 1시간 근사 | 칸 안 1분이라도 활성 |
| 1h grid 변형: MAP | 칸 안 실측 median, 침습 우선, 실측 없으면 직전 2칸 실측까지 | 원문 "측정 방식 병합"; MAP 측정 간격 p90 = 1h (output/eda/measurement_intervals.csv) | 비침습만, ffill 무제한 |
| 라벨용 lactate | Hyland 보간 (같은 쪽이면 선형, 임계 넘으면 6h 미만만 선형·아니면 앞뒤 3h, 시작·끝은 정상값 무한 fill) — 라벨에만 사용 | Hyland 2020 Methods. 미래 측정을 쓰므로 원문도 라벨에만 사용; 모델 입력 lactate는 과거 방향 fill만 (CLAUDE.md L3) | 라벨도 과거 방향 fill만 (onset 지연·과소 추정) |
| 상태 판정 방식 | 2-state(기준 미충족 = 정상)를 주 분석, Hyland 3-state(부분 충족 = 판단 불가)는 민감도 분석 | 3-state에서 eligible 양성 시점 620개(0.24%)뿐 → 학습 불가. MIMIC lactate 측정 간격 중앙값 5.3h(HiRID는 훨씬 촘촘)로 판단 불가 시간이 과다 (output/eda/label_summary_3state.csv) | 3-state 주 분석 |
| onset·incident | stay별 첫 onset만, onset 이후 시점은 예측 대상 제외 | CLAUDE.md hard rule "onset 이후 시점 제외"; 강의 "발병 이전 시점에서만 평가" | Hyland처럼 회복 후 재발도 포함 |
| horizon | 8시간 | Hyland 2020; 강의 "급성은 짧게(12h 이내)" | 12h |
| grid 간격 | 1시간 | 순환부전은 급성 (강의 노트); vital 측정 간격 중앙값 1h | 3h, 6h |
| lookback | 12시간 | 실습 설정; lab 측정 간격 중앙값 ~11h라 12h 창이면 lab 1회가 들어올 가능성이 높음 | 24h |
| 미래 창 unknown | 관찰된 onset이 없고 8h follow-up이 끝나면 음성 (Hyland). future_unknown_hours를 남겨 민감도 분석 가능 | Hyland 2020은 현재 시점 모호만 제외 | 실습: 미래에 unknown 하나라도 있으면 NA |
| 분할 | subject 단위 70/15/15, seed 383, 전체 static으로 생성 후 meta 대조 | HANDOFF 확정; 같은 환자의 여러 stay가 train/test에 섞이는 누수 방지 | stay 단위 분할 |
| concept 수 | 39개 (static 5, observation 23, input 6, output 1, procedure 4) | PDF ≥25, 강의 5개 테이블 각 ≥1 | — |
| itemid 병합 | 같은 개념·같은 단위·비슷한 분포면 병합 (예: creatinine 39+1377, lactate 391+1271+정맥 lactate) | PDF detailed p.4 예시; output/concept_candidates.csv의 p1/p50/p99 비교 | 커버리지 높은 itemid 하나만 |
| 혈압 측정 방식 | 침습(4,5,6,374,375) 우선, 없으면 비침습(15,16,17) | 침습 측정이 더 정확; 침습 MAP은 54% stay만 있어 비침습 병합 필수 (data_profile.md) | 침습만 |
| lactate 동맥·정맥 | 둘 다 사용 | Hyland 2020은 arterial + venous lactate 사용 | arterial만 (커버리지 감소) |
| 승압제 itemid | 970, 953, 962, 966/1211/1212, 979 사용. '(product)' 계열(2065, 1794, 1790, 2089, 2195) 제외 | product 계열은 unit 결측이 대부분이고 절반이 order 기록 → 용량 계산 불가 (scripts/search 결과) | product 계열 포함 |
| NE-equivalent 계수 | NE 1, epinephrine 1, dopamine 0.01, phenylephrine 0.1, vasopressin 2.5 (U/min당) | Goradia et al. 2021 J Crit Care (vasopressor dose equivalence); 실습 timeline.py | Komorowski 2018 원 계수 |
| 체중 | 3020 → 3021(lbs) → 257 → 2558 순서의 첫 유효값, 없으면 train 성별 median | static에 체중 없음; Admission weight가 가장 표준적. median은 split 이후 train으로만 fit | 체중 없는 stay 제외 |
| 수액 concept | d_items description 태그 'crystalloid fluid'·'colloid fluid' (flush·카테터 용 제외) | d_items가 description에 약물 분류 태그를 제공; PDF p.4 "crystalloid는 여러 itemid" | itemid 수작업 나열 |
| 운반 수액 분리 | 같은 입원에서 수액이 아닌 input 기록과 시작·끝 시각이 정확히 같은 수액 행 = 약물 희석·운반 수액(carrier). MDP action과 수액 해석은 소생 수액(fluid_ml)만, carrier_ml은 별도 feature | crystalloid 투여 행의 88%(부피 60%)가 약물과 같은 시각, 중앙값 50 mL vs 253 mL. 승압제 운반 수액이 섞이면 "승압제 = 항상 수액 동반" 착시 (리뷰 지적, 데이터로 확인) | 전체 IV 수액 |
| order 기록 | 제외 (concept 범위에서 113,786행, 정제 단계 2) | record_type=order 819,205행 = unknown_time both 전부 (교차표) → 시각 미상·투여 미확인 | order를 투여로 간주 |
| is_instant | rate 계산 안 함, 시작 칸에 bolus로 | endtime은 +30초 placeholder (PDF p.7) | 30초 주입으로 rate 계산 (비현실적 고용량) |
| input outlier | 약물별 rate 상한 (제품 최대 용량 약 2배), 수액 시간당 5,000 mL | PDF p.7 "amount뿐 아니라 rate로 판단" | amount만 |
| outlier 범위 | concept_map.yaml bounds, set_missing | Harutyunyan 2019 MIMIC benchmark 범위·실습 concept.yaml; 행 삭제 대신 값만 결측 (실습 refining.yaml) | 분위수 clipping |
| 중복 | exact duplicate 제거; 같은 칸 여러 값은 concept별 aggregation (vital median, lactate max) | PDF p.6 "latest/median/mean 가능, 근거 제시"; lactate max는 보수적(라벨 민감도) | latest 값 |
| 시간 오류 | 역전 구간 제거, 입원 기간 밖 제거, ICU 재원 밖 점 기록은 grid에서 제외 | PDF p.6 charttime ∉ [admittime, dischtime] 예시 | flag만 |
| 불일치 | 같은 시각 SBP < DBP면 세 값 결측, MAP ∉ [DBP, SBP]면 MAP 결측 | PDF p.4 예시; 생리적으로 불가능 | 행 삭제 |
| 비식별화 값 '___' | 결측 (96,676건) | 값이 가려진 lab | 0 또는 제거 |
| ffill 상한 | vital 4h, GCS·체온·FiO2 8h, lactate·glucose·pH·PaO2 12h, 나머지 lab 24h | 측정 간격 p75–p90 (output/eda/measurement_intervals.csv) | 무제한 ffill |
| 결측 처리 | 측정 결측은 NaN 유지 + observed/elapsed/count 지표. urine 무기록 = NaN. input·procedure 무기록 = 0은 해당 테이블 기록이 있는 stay만 | PDF p.8 "기록 없음 ≠ 없음"; ICU 투약은 기록 의무 (Hyland·Komorowski 같은 가정) | 0 대입 |
| SOFA | feature로 쓰지 않고 성분 변수 직접 사용 | 실습 SOFA는 결측 성분 = 0점 (결측을 정상으로 처리, CLAUDE.md 위반) | 실습 SOFA |
| 파생 변수 | PaO2/FiO2, shock index(HR/SBP) | SOFA 호흡 (Vincent 1996); Allgöwer shock index | — |
| tabular feature | 12h 창 last·mean·min·max·slope + 측정 횟수 + static(나이·성별·키·입원유형·ICU유형·Charlson) | Hyland 2020 multi-resolution summaries; 측정 빈도 자체가 정보 (informative missingness) | last만 |
| dx_* 제외 | 예측 feature에서 제외, 표현형 기술용으로만 | PDF detailed p.5: 입원 중 생긴 질환 포함 가능 → 미래 정보 | 포함 |
| 모델 | LR(기준선), LightGBM, LSTM(circEWS), GRU-D, Transformer | PDF Task 2 (LR + 트리 + DL); Hyland 2020(GBM·LSTM), Che 2018(GRU-D), Zerveas 2021(Transformer) | XGBoost |
| LR | train median 대입 + 표준화 + L2, C는 val AUPRC로 선택 | 양성이 드물어 AUPRC가 더 정보적 (Saito & Rehmsmeier 2015) | 결측 지표 별도 |
| DL 학습 | AdamW, batch 512, max 15 epoch, val AUPRC early stopping(patience 3). 학습률은 두 설정(1e-3 / 3e-4) 중 모델별 val AUPRC가 높은 쪽: LSTM·GRU-D 3e-4, Transformer 1e-3 | 실습은 3 epoch 시연용; 첫 설정에서 LSTM이 2 epoch부터 과적합 (output/prediction/dl_training_history.csv) | 실습 설정 그대로 |
| 임계값 | val F1 최대 → test 적용 | 실습 select_threshold; test로 임계값을 정하면 낙관적 편향 | recall 고정 |
| CI | 환자 단위 cluster bootstrap 1,000회 | 같은 환자의 시점은 상관 → 행 bootstrap은 CI 과소 | 행 bootstrap |
| 이벤트 평가 | onset 전 8h 안 경보 여부 (event recall), 경보 후 8h 안 onset (alarm precision), 4h silencing | Hyland 2020 alarm 평가 (원문 30분 silencing은 5분 grid 기준) | 시점 평가만 |
| calibration | reliability diagram, Brier, ECE(10 quantile bin), Platt·isotonic (val fit) | Van Calster 2019 calibration hierarchy | — |
| subgroup | 성별, 나이(<50, 50–64, 65–79, ≥80), ICU 유형, 입원 유형, 인종 | 공정성 점검; PDF Task 2 | — |
| 해석 | LR 표준화 계수, LightGBM TreeSHAP (pred_contrib), 환자 1명 타임라인 | Lundberg 2020 TreeSHAP | permutation importance |
| torch·lightgbm 분리 실행 | Task 2 tabular와 DL을 별도 프로세스로 | 두 라이브러리의 libomp 충돌로 같은 프로세스에서 segfault (macOS 실측) | — |
| 표현형 입력 (3-1, 입실 위험 분류) | ICU 입실 후 첫 24h 요약 21개 + 나이, 관측 ≥12h. 처치 강도·GCS가 들어 있어 진료 행동도 반영 (생리 변수만으로 다시 묶으면 ARI 0.35) | 재원 중앙값 71.5h라 72h 창은 손실 큼; SOFA·APACHE 첫 24h 최악값 관행; Seymour 2019 초기값 기반 | 72h, 시간별 동적 |
| 표현형 모델 | KMeans (train fit, val/test는 할당) | Seymour et al. 2019 JAMA sepsis phenotypes와 같은 방법 | DPSOM, GMM |
| k | k ≥ 3 중 silhouette 최대 → k = 5 | k=2(silhouette 0.16)는 경증/중증 이분이라 임상 정보 부족; k=5에서 임상적으로 구분되는 간부전·쇼크 군 출현 | k=2, k=4 |
| 표현형 안정성 | bootstrap 30회·seed 10개 ARI, test 별도 fit ARI | Hennig 2007 cluster stability | — |
| MDP 코호트 | 첫 onset이 있는 stay, [onset−4h, onset+48h], 입원당 1개, 사망 기록 충돌 제외 | Komorowski 2018 (onset −24h ~ +48h, 4h); 입원당 1개로 사망 reward 중복 방지 | 전체 ICU stay |
| MDP state | 4h 블록 20개 변수의 KMeans 100개 + terminal 2개 | Komorowski 2018 (750 state, 대규모 코호트); 이 코호트 train transition 19,059개라 state당 ~190 | 750 |
| MDP action | 수액 5 × NE-eq 5 = 25, bin 0 = 무투여, 나머지 train 사분위 | Komorowski 2018 | — |
| MDP reward | terminal 생존 +100, 원내 사망 −100, 중간 0 | Komorowski 2018 | SOFA·lactate 중간 보상 (Raghu 2017) |
| 지원 action 제한 | train에서 ≥5회 관측된 (s,a)만 허용 | 관측되지 않은 처치로의 외삽 방지 (Gottesman 2019) | 제한 없음 |
| OPE | WIS (환자 bootstrap CI) + ESS 보고 + WDR + 의사 정책 혼합 정책 계열 + 모델 기반 V | Thomas 2015 WIS; Thomas & Brunskill 2016 WDR; Gottesman 2019는 ESS 보고를 권고 | WIS만 |
| 성능 층화 | 예측 시점의 현재 상태(완전 정상 / lactate만 / MAP·승압제만)별 지표 | 2-state 정상에 부분 충족 시간이 섞여 있어 "두 번째 기준 도착" 예측이 전체 AUROC를 끌어올리는지 확인 | 전체 지표만 |
| 순환부전 표현형 (3-2) | 첫 onset이 있는 stay 2,491개, onset 후 첫 12h 생리 변수 17개 + 나이 (처치·GCS 제외), KMeans k ≥ 3 중 silhouette 최대 → k = 4. 이름은 클러스터 중심 z값의 고정 규칙으로 부여 | PDF 예시 "first 12 hours after condition onset"; 처치를 결과로 비교해야 Task 4와 연결됨; GCS는 진정 영향 | 전체 ICU 입실 표현형만 |
| 경보 리드타임 | event recall을 첫 경보가 onset 2h·4h 이상 전인 경우로도 보고 | 리드타임 중앙값 1h는 개입 시간이 짧음 (리뷰 지적) | 전체 recall만 |
| MDP 보상 민감도 | 종료 보상 + 중간 보상 r = −2·tanh(Δlactate) + tanh((MAP′−65)/10) | Jeter et al. 2019: 장기 결과만 보상이면 용량–혈압 관계를 배우지 못함; Raghu 2017 중간 보상 형식 | 종료 보상만 |
| 경보 silencing | 4h (스펙 초안 1h에서 변경) | 1h grid에서 1h silencing은 억제 효과가 없음; Hyland 원문 30분 silencing은 5분 grid의 6 step | 1h |
| OPE 확률적 정책 | softmax(Q/τ), τ = 5, 20을 WIS·WDR 표에 추가 | 조교 실습 시연에서 ESS ≈ 1의 개선안으로 언급; τ = 20에서도 ESS 2.7 → 한계는 데이터 크기 | ε-greedy만 |
| 발표: 주제 차별화 | '연구 질문'과 '실습과 달라진 점' 슬라이드 추가, 문제 슬라이드에 '왜 순환부전인가' | 주제가 수업 예시와 같아 차별점을 깊이로 보여야 함; 근거 Vincent & De Backer 2013 | 주제 변경 |
