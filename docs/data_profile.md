# Data profile (직접 측정, 2026-11-21)

## 규모
| table | rows | parquet | 비고 |
|---|---|---|---|
| observation | 92,958,384 | 402 MB, ZSTD, 579 row groups | stay_id, hadm_id, subject_id, itemid, charttime, value, unit |
| input | 4,597,424 | 61 MB | + starttime, endtime, amount, unit, unknown_time, record_type, is_instant |
| output | 689,467 | 5.6 MB | charttime, value, unit |
| procedure | 414,532 | 7.5 MB | starttime, endtime, value, unknown_time, is_date |
| static | 7,340 | 0.4 MB | 32 columns, 1 row per ICU stay |
| d_items | 36,365 | 1.5 MB | itemid, label, description (concept 컬럼 없음) |

- 환자 4,000 / 입원 6,080 / ICU stay 7,340. 날짜는 2110~2210년으로 shift된 MIMIC 계열
- ICU 재원 시간: 중앙값 71.5h, IQR 37.1~149.7h, p95 456.6h, 합계 약 954,437h
  - 1h grid 약 95만 행, 3h 약 32만, 6h 약 16만
- admission_type: emergency 6,608 / elective 732
- icu_type: cardio 2,490 / medical 1,792 / surg_trauma 1,703 / med_surg 1,011 / neuro 313 / other 31
- gender: male 4,393 / female 2,947. age 중앙값 66
- death_adm=1: 1,240 stay (16.9%). death_record_conflict=true: 55
- deathtype: survived 3,577 / in 1,996 / out 1,675 / 기타 error 플래그 포함 소수

## Circulatory failure 핵심 item 커버리지
| concept | itemid | label | rows | stays |
|---|---|---|---|---|
| MAP | 6 | MAP (arterial) | 452,961 | 3,930 (54%, non-invasive MAP 병합 필요) |
| lactate | 391 | Lactic Acid | 46,177 | 5,804 |
| lactate | 1271 | Lactate (Arterial) | 38,587 | 4,564 |
| creatinine | 1377 | Creatinine [Blood] | 210,731 | 7,172 |
| creatinine | 39 | serum_creatinine | 72,426 | 7,196 |
| norepinephrine | 970 (input) | NE (norepinephrine) | 70,533 | 2,029 |
| norepinephrine | 2065 (input) | Norepinephrine (product) | 5,184 | 2,157 |
| phenylephrine | 966 / 1211 / 2089 (input) | | 27,348 / 8,439 / 5,662 | |
| vasopressin | 979 / 2195 (input) | | 6,196 / 1,846 | |
| epinephrine | 953 / 1794 (input) | | 4,972 / 1,092 | |
| dopamine | 962 / 1790 (input) | | 2,363 / 348 | |
| urine | 2317 (output) | Urine via Foley | 475,113 | 5,923 |
| urine | 2318 / 2319 / 2323 / 2372 (output) | voided, condom, straight cath, OR | | |
| urine+irrigant | 2378 (output) | GU irrigant + urine volume OUT | 558 | 79 (irrigant 차감 필요) |

주의: observation에는 "Infusion rate: NE" 같은 input 부속 item(7802 등)도 있음. 혼동 금지.

## Practice 코드와의 차이
- practice는 dataset/*-mini.parquet (static_information, item_identifiers, measurements, inputevents, outputevents, procedures)를 읽고, item_identifiers에 이미 concept 컬럼이 매핑돼 있었음
- 과제 데이터는 테이블 이름이 다르고(observation, input, output, procedure, static, d_items) d_items에 concept 매핑이 없음 -> concept 매핑을 우리가 직접 만들어야 함. 이게 핵심 작업
- practice 설정: grid 1h, forward-fill 6h, lookback 12h, horizon circulatory_failure 8h / aki 24h, incident_only
- practice 모델: LR, LightGBM, LSTM(circEWS), Transformer(Zerveas 2021), GRU-D(Che 2018) / KMeans, DPSOM, T-DPSOM / tabular MDP(750 states, 25 actions, 4h, gamma 0.99, terminal ±100), Dueling DDQN + PER(Raghu 2017)
