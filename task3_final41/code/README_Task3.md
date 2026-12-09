# HSE Task 3 표현형 분석
입력은 Task 1 산출물 폴더(HSE_Task1)의 `data/grid.parquet`, `data/labels.parquet`, `data/static.parquet`, `splits/patient_splits.csv`다. 원본 Parquet 6개는 필요 없다. Python 3.12 환경에서 실행한다.

```bash
python -m pip install -r requirements-task3.txt
python run_task3.py /path/to/HSE_Task1 /path/to/result     # results/, figures/, data/ 생성
python task3_checks.py /path/to/HSE_Task1 /path/to/result  # results/validation.json
python -m pytest -q
```

- 설정은 `config/phenotyping.yaml` 하나다. 입력 창(onset 후 12시간), 변수와 요약 방법, log 변환 변수, k 선택 규칙, 안정성·민감도 분석, 이름 규칙이 모두 여기에 있고 코드에는 숫자 상수를 두지 않았다.
- 분석 코드는 `src/tasks/task3_phenotyping.py`다. 팀 저장소에 합칠 때는 이 파일과 `config/phenotyping.yaml`을 같은 경로에 넣으면 된다. `src/viz.py`는 팀 저장소의 공통 그림 스타일과 같은 파일이다.
- 대입값·평균·표준편차·군집 중심은 train 환자로만 계산하고 `results/preprocessing_train_stats.json`에 저장한다. validation·test는 배정만 한다.
- 무작위 요소는 모두 seed 383(`config/task.yaml`과 같은 값)에서 출발하므로 같은 입력이면 같은 결과가 나온다. `task3_checks.py`가 저장된 z값으로 다시 학습해 배정이 같은지(ARI 1.0) 확인한다.
- 사망률은 사망 기록이 서로 모순되는 stay(`death_record_conflict`, 18건)를 빼고 계산한다. 비교 변수 정의는 `Task3_분석기준.docx`에 있다.
- 결과표 csv는 Task 1과 같이 utf-8-sig로 저장한다. 데이터 크기가 작아 `data/`도 csv로 저장했다.
- 실행 환경: 이 묶음의 결과는 numpy 2.5.3, pandas 3.0.5, matplotlib 3.11.2, scikit-learn 1.9.1, scipy 1.18.1에서 만들었다. requirements는 팀 Task 1 고정 버전에 맞췄으므로 버전 차이로 소수점 아래 값이 조금 다를 수 있다.
