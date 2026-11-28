"""HSE final project source package.

주의: lightgbm과 torch는 서로 다른 libomp를 로드해 같은 프로세스에서 쓰면 segfault가 난다 (macOS 실측).
그래서 Task 2는 트리 모델(src.tasks.task2_fit_tabular)과 DL(src.tasks.task2_fit_neural)을 별도 프로세스로 학습한다.
"""
