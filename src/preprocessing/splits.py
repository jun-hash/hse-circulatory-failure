"""환자(subject) 단위 train/validation/test 분할 (스펙 §5 S4). 모든 fit의 train 범위를 정하는 단일 출처."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Collection, Literal
import hashlib
import json

import numpy as np
import pandas as pd

SplitName = Literal["train", "validation", "test"]


class SplitMismatchError(RuntimeError):
    pass


@dataclass(frozen=True)
class Splits:
    train: frozenset[int]
    validation: frozenset[int]
    test: frozenset[int]

    def of(self, subject_id: int) -> SplitName:
        for name in ("train", "validation", "test"):
            if subject_id in getattr(self, name):
                return name  # type: ignore[return-value]
        raise KeyError(subject_id)

    def to_frame(self) -> pd.DataFrame:
        rows = [(s, name) for name in ("train", "validation", "test") for s in sorted(getattr(self, name))]
        return pd.DataFrame(rows, columns=["subject_id", "split"])

    def restrict(self, subjects: Collection[int]) -> "Splits":
        keep = frozenset(int(s) for s in subjects)
        return Splits(self.train & keep, self.validation & keep, self.test & keep)

    def assert_valid(self, all_subjects: Collection[int]) -> None:
        a, b, c = self.train, self.validation, self.test
        if a & b or a & c or b & c:
            raise SplitMismatchError("splits overlap")
        if (a | b | c) != frozenset(int(s) for s in all_subjects):
            raise SplitMismatchError("splits do not cover all subjects")


def _subjects_hash(subjects) -> str:
    return hashlib.sha256(",".join(map(str, sorted(subjects))).encode()).hexdigest()[:16]


def make_splits(static: pd.DataFrame, seed: int, ratios: tuple[float, float, float], path: Path | str) -> Splits:
    path = Path(path)
    subjects = np.sort(static.subject_id.unique())
    meta = {"seed": seed, "ratios": list(ratios), "n_subjects": int(len(subjects)), "subjects_hash": _subjects_hash(subjects)}
    meta_path = path.with_name("split_meta.json")
    if path.exists():
        stored = json.loads(meta_path.read_text())
        if stored != meta:
            raise SplitMismatchError(f"existing split meta {stored} != requested {meta}")
        frame = pd.read_csv(path)
        splits = Splits(*(frozenset(frame.loc[frame.split == n, "subject_id"].astype(int)) for n in ("train", "validation", "test")))
    else:
        rng = np.random.default_rng(seed)
        shuffled = rng.permutation(subjects)
        n_train = int(round(ratios[0] * len(subjects)))
        n_val = int(round(ratios[1] * len(subjects)))
        splits = Splits(frozenset(map(int, shuffled[:n_train])), frozenset(map(int, shuffled[n_train:n_train + n_val])),
                        frozenset(map(int, shuffled[n_train + n_val:])))
        path.parent.mkdir(parents=True, exist_ok=True)
        splits.to_frame().to_csv(path, index=False)
        meta_path.write_text(json.dumps(meta, indent=2))
    splits.assert_valid(subjects)
    return splits
