# HSE Final Project (IMEN 헬스시스템엔지니어링, EHR)

이 레포는 고려대 헬스시스템엔지니어링 기말 프로젝트다. 시작 전에 HANDOFF.md를 끝까지 읽을 것.

## 폴더
- dataset/ : 과제 데이터 parquet 6개 (수정 금지)
- practice_reference/ : 교수 제공 실습 코드 (읽기 전용 레퍼런스, 수정 금지. 필요한 코드는 src/로 복사해서 수정)
- docs/ : 요구사항 PDF, 수업 녹음 요약, 수업 논문, 데이터 프로파일
- config/ src/ output/ notebook.ipynb report.md : 우리가 만드는 제출물

## Hard rules
- 요구사항 기준: docs/final_project-guideline.pdf, docs/final_project-detailed_instructions.pdf, docs/lecture-note-1111.md
- train/val/test 분할은 subject_id 단위. scaler/imputer/클러스터 중심은 train에서만 fit
- forward-fill은 과거 방향만, concept별 최대 유지시간은 config에 명시
- 예측 대상 시점은 onset 이전만 (incident only, include_current false). onset 이후 시점 제외
- 결측을 0이나 "없음"으로 처리하지 말 것 (input/output/procedure 포함)
- observation.parquet(9,300만 행)은 통째로 읽지 말 것. pyarrow filters로 필요한 itemid만 읽기
- 모든 전처리 규칙(itemid 병합, outlier 범위, dedup, 시간 오류)은 config/*.yaml에 두고 report에 근거(논문 또는 데이터)와 함께 기록
- 모든 성능 지표는 bootstrap 95% CI 포함
- seed 383 고정. notebook.ipynb는 위에서 아래로 한 번에 재실행 가능해야 함
- 결정마다 docs/decisions.md에 한 줄씩: 결정 / 선택 / 근거(논문 또는 데이터) / 대안
- 주석과 report는 한국어 가능. 발표용 그림의 제목, 축, 범례는 영어

## Phase gate
각 Phase 끝에서 멈추고, 핵심 숫자와 그림 경로만 요약해서 보고한 뒤 승인을 기다릴 것.
AUROC 0.95 이상이나 positive 비율이 이상하면 leakage나 라벨 오류부터 의심할 것.
