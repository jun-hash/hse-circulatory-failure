"""Task 2만 실행 (전처리 캐시 필요).

실행: 레포 루트에서 `uv run python scripts/run_task2.py`            # 5개 모델 다시 학습 + 평가
      `uv run python scripts/run_task2.py --eval-only`              # 저장된 예측으로 평가만
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.tasks import task2_prediction
r = task2_prediction.run(pathlib.Path("output").resolve(), refit="--eval-only" not in sys.argv, log=lambda m: print(m, flush=True))
print(r["metrics"].round(3).to_string()); print(r["alarms"].round(3).to_string())
