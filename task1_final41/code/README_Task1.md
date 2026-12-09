# HSE Task 1 전처리
기준 소스는 jun-hash/hse-circulatory-failure의 main 커밋 728090c5846c601085644ea5613334893de4c755이다. 원본 6개 Parquet가 같은 디렉터리에 있어야 한다. Python 3.12 환경에서 실행한다.

```bash
python -m pip install -r requirements-task1.txt
python run_task1.py /path/to/raw /path/to/result
python -m pytest -q
```

run_task1.py는 전체 환자를 16개 묶음으로 처리한다. 환자별 기록을 한 묶음에 두고 원본 EVENTS, refining, timeline, labels 함수를 호출한다. 환자 분할과 체중 대체 통계는 전체 train에 대해 한 번만 계산한다. 임시 파일은 출력 폴더와 같은 디스크에 쓴다.

- cache/events_refined.parquet의 value는 정제·단위변환 값이다. value_text와 unit은 원자료를 추적하는 열이므로 수치 해석에는 concept_map의 목표 단위를 쓴다.
- grid는 시간 칸 종료 시점 기준이다. states의 lbl_*와 labels의 first_onset, future_unknown_hours 등은 라벨 전용이다. 시간별 파일은 stay_id, timestamp로 결합한다.
- capillary_refill_raw는 같은 시각의 좌우 중 큰 값, 같은 시간 칸의 마지막 평가다. count는 좌우 병합 후 평가 시각 수다. EVENTS에는 좌우가 별도로 남는다.
- 약물 보정 체중은 칸 종료 시점까지 기록된 소스 중 기존 우선순위가 가장 높은 소스의 첫 유효 체중이다. 없으면 train 성별 중앙값을 쓰며 weight_imputed가 True다. 시간 칸 전체의 평균 용량을 표현하므로 투여 순간 체중의 추정치와 차이가 날 수 있다.
- EDA 비교용 baseline39 폴더는 원저장소에 실린 39개 결과다. final41 열은 이번 실행의 산출값이다. 기존 39개 코드를 독립 재실행한 대조 실험과 구별한다.
- 신규 5개 변수는 모델 입력 목록에서 사용 가능하도록 연결했다. Task 2–4 모델 학습은 이번 실행 범위 밖이다.
