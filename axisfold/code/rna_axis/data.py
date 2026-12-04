"""Lossless readers for the frozen all-label, zero-based RNA benchmark.

Source collections (CRW/RFAM/etc.) and isolation groups are metadata; neither is
claimed to identify biological families. No base, span, length, or label filter
is applied by this module.
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable

import numpy as np

# Keep this mapping stable in saved models. Lowercase inputs encode identically,
# but RNARecord.sequence always preserves the original string.
VOCAB = {
    "<PAD>": 0,
    "<UNK>": 1,
    "A": 2,
    "C": 3,
    "G": 4,
    "U": 5,
    "T": 6,
    "R": 7,
    "Y": 8,
    "S": 9,
    "W": 10,
    "K": 11,
    "M": 12,
    "B": 13,
    "D": 14,
    "H": 15,
    "V": 16,
    "N": 17
}
UNK_IDX = VOCAB["<UNK>"]
CANONICAL_PAIRS = frozenset({"AU", "UA", "GC", "CG", "GU", "UG"})


@dataclass
class RNARecord:
    id: str
    sequence: str
    pairs: list[tuple[int, int]]
    group: str | None = None
    source: str = "unknown"
    length: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("record id must be a nonempty string")
        if not isinstance(self.sequence, str):
            raise ValueError(f"{self.id}: sequence must be a string")
        if self.length is None:
            self.length = len(self.sequence)
        if isinstance(self.length, bool) or not isinstance(self.length, Integral):
            raise ValueError(f"{self.id}: length must be an integer")
        if self.length != len(self.sequence):
            raise ValueError(
                f"{self.id}: declared length {self.length} != sequence length {len(self.sequence)}")
        self.length = int(self.length)
        self.pairs = validate_pairs(self.pairs, self.length, context=self.id)
        if self.group is not None and (not isinstance(self.group, str) or not self.group):
            raise ValueError(f"{self.id}: group must be a nonempty string or None")
        if not isinstance(self.metadata, dict):
            raise ValueError(f"{self.id}: metadata must be a dictionary")


def validate_pairs(pairs: Iterable,
                   length: int,
                   *,
                   context: str = "pairs",
                   allow_multiple_partners: bool = False) -> list[tuple[int, int]]:
    """Canonicalize orientation, rejecting invalid or duplicate annotations.

    Orientation normalization is lossless: (j,i) and (i,j) describe one edge.
    Repeated edges, including a repeated reversed edge, are errors, not silently
    deduplicated labels. Candidate graphs can explicitly allow multiple partners.
    """
    result: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    partner: dict[int, int] = {}
    for n, pair in enumerate(pairs):
        try:
            valid_shape = len(pair) == 2
        except TypeError:
            valid_shape = False
        if not valid_shape:
            raise ValueError(f"{context}: pair {n} must have exactly two indices")
        i, j = pair
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in (i, j)):
            raise ValueError(f"{context}: pair {n} indices must be integers")
        i, j = int(i), int(j)
        if not 0 <= i < length or not 0 <= j < length:
            raise ValueError(f"{context}: out-of-bounds pair {(i, j)} for length {length}")
        if i == j:
            raise ValueError(f"{context}: self-pair {(i, j)}")
        i, j = sorted((i, j))
        if (i, j) in seen:
            raise ValueError(f"{context}: duplicate pair {(i, j)}")
        if not allow_multiple_partners and (i in partner or j in partner):
            raise ValueError(f"{context}: multiple partners at pair {(i, j)}")
        seen.add((i, j))
        partner[i], partner[j] = j, i
        result.append((i, j))
    return result


def encode_sequence(sequence: str) -> np.ndarray:
    """Return one int64 token per input character, with unknowns mapped to UNK."""
    if not isinstance(sequence, str):
        raise TypeError("sequence must be a string")
    return np.fromiter((VOCAB.get(base.upper(), UNK_IDX) for base in sequence),
                       dtype=np.int64,
                       count=len(sequence))


def infer_source(identifier: str, explicit: Any = None) -> str:
    """Collection label only; never infer a family from a name or identifier."""
    if isinstance(explicit, str) and explicit:
        return explicit
    match = re.match(r"^bpRNA_([^_]+)_", identifier, flags=re.IGNORECASE)
    if match:
        value = match.group(1)
        return "tmRNA" if value.upper() == "TMRNA" else value.upper()
    return "unknown"


def load_components(path: str | Path) -> dict[str, str]:
    result: dict[str, str] = {}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if not reader.fieldnames or not {"id", "group"}.issubset(reader.fieldnames):
            raise ValueError(f"{path}: components TSV requires id and group columns")
        for line_number, row in enumerate(reader, 2):
            identifier, group = row["id"], row["group"]
            if not identifier or not group:
                raise ValueError(f"{path}:{line_number}: empty component id/group")
            if identifier in result:
                raise ValueError(f"{path}:{line_number}: duplicate component id {identifier}")
            result[identifier] = group
    return result


def load_records(path: str | Path, components_path: str | Path, *, limit: int = 0) -> list[RNARecord]:
    """Load exactly the JSONL records given; validate rather than fix labels."""
    path = Path(path)
    components = load_components(components_path) if components_path is not None else None
    records: list[RNARecord] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("JSONL record must be an object")
                identifier = raw["id"]
                if identifier in seen_ids:
                    raise ValueError(f"duplicate record id {identifier}")
                group = raw.get("group")
                if components is not None:
                    if identifier not in components:
                        raise ValueError(f"id {identifier} absent from supplied components TSV")
                    if group is not None and group != components[identifier]:
                        raise ValueError(f"group conflict for {identifier}")
                    group = components[identifier]
                metadata = {
                    k: v
                    for k, v in raw.items()
                    if k not in {"id", "sequence", "pairs", "group", "source", "length"}
                }
                records.append(
                    RNARecord(identifier,
                              raw["sequence"],
                              raw["pairs"],
                              group=group,
                              source=infer_source(identifier, raw.get("source")),
                              length=raw.get("length"),
                              metadata=metadata))
                seen_ids.add(identifier)
                if limit and len(records) == limit:
                    break
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return records
