"""HSE final project source package (ICU 순환부전: Task 1–4).

구성
- io.py, pipeline.py, preprocessing/ : Task 1 데이터 준비 (로드 → EVENTS → 정제 → 분할 → 1시간 grid → 라벨)
- eda.py, tasks/task1_eda.py          : Task 1 EDA 표와 그림
- modeling/, tasks/task2_prediction.py : Task 2 예측 (LR · LightGBM · LSTM · GRU-D · Transformer)
- tasks/task3_phenotyping.py          : Task 3 표현형 (KMeans)
- tasks/task4_policy.py               : Task 4 수액·승압제 MDP
- viz.py                              : 공통 그림 스타일

주의: lightgbm과 torch는 서로 다른 libomp를 로드해 같은 프로세스에서 쓰면 segfault가 난다 (macOS 실측).
그래서 Task 2는 트리 모델(src.tasks.task2_prediction.fit_tabular)과 DL(src.tasks.task2_prediction.fit_neural)을
별도 프로세스로 학습한다.
"""
