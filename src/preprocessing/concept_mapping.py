"""Task 1 concept 매핑: config/concept_map.yaml 로드·검증 (스펙 §6 C1, §7 F1).

- concept_map.yaml이 itemid 지식의 유일한 출처다 (concept ↔ itemid, 단위, 생리 범위, ffill 상한, 근거).
- 검증 규칙: concept ≥ 25, 5개 테이블 각 ≥ 1, itemid는 한 concept에만 소속, 모든 concept에 근거(evidence) 필수,
  numeric concept은 unit·bounds·ffill_hours·aggregation 필수, itemid는 d_items에 있고 실제로 기록돼 있어야 함.
- 출력: ConceptMap (다른 모듈이 테이블별 itemid·concept을 묻는 인터페이스)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

import pandas as pd
import yaml

TABLES = ("static", "observation", "input", "output", "procedure")


class ConceptMapError(ValueError):
    """concept_map.yaml이 검증 규칙을 어길 때."""


@dataclass(frozen=True)
class ConceptMap:
    """검증된 concept 정의. concepts[name] = yaml의 concept spec (table, kind, itemids, ...)."""
    concepts: Mapping[str, dict]
    redacted_tokens: tuple[str, ...] = ("___",)
    tag_itemids: Mapping[str, frozenset] = field(default_factory=dict)   # description_tag concept → itemid 집합

    def by_table(self, table: str) -> dict[str, dict]:
        """해당 테이블에서 오는 concept만."""
        return {k: v for k, v in self.concepts.items() if v["table"] == table}

    def concept_itemids(self, name: str) -> frozenset[int]:
        """concept 하나의 모든 itemid (itemids, members, components, irrigant, description_tag 포함)."""
        spec = self.concepts[name]
        ids: set[int] = set(spec.get("itemids", []))
        for member in spec.get("members", {}).values():
            ids |= set(member["itemids"])
        for component in spec.get("components", {}).values():
            ids.add(component["itemid"])
        if "irrigant" in spec:
            ids |= {spec["irrigant"]["out_itemid"], spec["irrigant"]["in_itemid"]}
        ids |= set(self.tag_itemids.get(name, frozenset()))
        return frozenset(int(i) for i in ids)

    def itemids(self, table: str) -> frozenset[int]:
        """테이블에서 읽어야 할 itemid 전체."""
        out: set[int] = set()
        for name in self.by_table(table):
            out |= self.concept_itemids(name)
        return frozenset(out)

    def item_to_concept(self, table: str) -> dict[int, str]:
        """itemid → concept 이름."""
        mapping: dict[int, str] = {}
        for name in self.by_table(table):
            for i in self.concept_itemids(name):
                mapping[i] = name
        return mapping


def _resolve_tags(concepts: Mapping[str, dict], d_items: pd.DataFrame, used: Mapping[str, set]) -> dict[str, frozenset]:
    """description_tag(예: 'crystalloid fluid')로 정의된 input concept의 itemid를 d_items에서 찾는다."""
    result = {}
    tags = d_items.description.fillna("").str.lower().str.split(";").apply(lambda xs: {x.strip() for x in xs[1:]})
    for name, spec in concepts.items():
        tag = spec.get("description_tag")
        if not tag:
            continue
        excluded = {t.lower() for t in spec.get("exclude_tags", [])}
        has = tags.apply(lambda s: tag.lower() in s and not (s & excluded))
        label_ex = d_items.label.fillna("").str.contains("flush", case=False)
        ids = set(d_items.loc[has & ~label_ex, "itemid"].astype(int)) & used.get(spec["table"], set())
        result[name] = frozenset(ids)
    return result


def load_concept_map(path: Path | str, d_items: pd.DataFrame,
                     used_itemids: Mapping[str, set] | None = None) -> ConceptMap:
    """yaml을 읽어 description_tag를 itemid로 풀고, 검증을 통과한 ConceptMap을 돌려준다."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    concepts = raw["concepts"]
    used_itemids = used_itemids or {}
    tag_ids = _resolve_tags(concepts, d_items, used_itemids)
    cmap = ConceptMap(concepts=concepts, redacted_tokens=tuple(raw.get("redacted_tokens", ["___"])), tag_itemids=tag_ids)
    validate_concept_map(cmap, d_items, used_itemids)
    return cmap


def validate_concept_map(cmap: ConceptMap, d_items: pd.DataFrame, used_itemids: Mapping[str, set]) -> None:
    """모듈 docstring의 검증 규칙을 확인하고, 어기면 ConceptMapError를 낸다."""
    known = set(d_items.itemid.astype(int))
    counts = {t: 0 for t in TABLES}
    seen: dict[int, str] = {}
    for name, spec in cmap.concepts.items():
        table = spec.get("table")
        if table not in TABLES:
            raise ConceptMapError(f"{name}: unknown table {table}")
        counts[table] += 1
        if not spec.get("evidence"):
            raise ConceptMapError(f"{name}: evidence is required")
        if table == "static":
            continue
        ids = cmap.concept_itemids(name)
        if not ids:
            raise ConceptMapError(f"{name}: no itemids")
        missing = ids - known
        if missing:
            raise ConceptMapError(f"{name}: itemids not in d_items: {sorted(missing)}")
        if used_itemids.get(table):
            absent = ids - used_itemids[table]
            if absent:
                raise ConceptMapError(f"{name}: itemids never recorded in {table}: {sorted(absent)}")
        for i in ids:
            if (i in seen) and seen[i] != name:
                raise ConceptMapError(f"itemid {i} belongs to both {seen[i]} and {name}")
            seen[i] = name
        if spec["kind"] == "numeric":
            for key in ("unit", "bounds", "ffill_hours", "aggregation"):
                if key not in spec:
                    raise ConceptMapError(f"{name}: numeric concept needs {key}")
    if len(cmap.concepts) < 25:
        raise ConceptMapError(f"only {len(cmap.concepts)} concepts; at least 25 required")
    empty = [t for t, n in counts.items() if n == 0]
    if empty:
        raise ConceptMapError(f"no concept from tables {empty}")
