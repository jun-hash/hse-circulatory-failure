import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from src.tasks import task2_prediction
r = task2_prediction.run(pathlib.Path("output").resolve(), refit="--eval-only" not in sys.argv, log=lambda m: print(m, flush=True))
print(r["metrics"].round(3).to_string()); print(r["alarms"].round(3).to_string())
