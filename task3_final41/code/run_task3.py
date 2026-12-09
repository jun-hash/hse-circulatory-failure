"""Task 3 표현형 분석 전체 실행: Task 1 산출물(HSE_Task1) → 결과표·그림·유형 배정.

python run_task3.py /path/to/HSE_Task1 /path/to/result
"""
from pathlib import Path
import argparse

import yaml

from src.tasks import task3_phenotyping

ROOT = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description="HSE Task 3: circulatory-failure phenotyping")
    ap.add_argument("task1_root", type=Path, help="HSE_Task1 폴더 (data/, splits/ 포함)")
    ap.add_argument("out", type=Path, help="결과 폴더 (results/, figures/, data/ 가 만들어짐)")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "phenotyping.yaml")
    a = ap.parse_args()
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    task3_phenotyping.run(a.task1_root, a.out, cfg)


if __name__ == "__main__":
    main()
