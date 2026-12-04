"""Sparse exact-pair evaluation and explicit candidate-recall ceilings.

All coordinates are zero-based. Each unordered edge is counted once. Empty
reference records contribute false positives to micro precision, while their
undefined recall is omitted from recall averages. Isolation-group averaging
is a sensitivity analysis, not a certification of cross-family generalization.
"""
from __future__ import annotations

from collections import defaultdict
from numbers import Integral
from typing import Any, Iterable

import numpy as np

from .data import CANONICAL_PAIRS, RNARecord, validate_pairs

FAR_THRESHOLDS = (256, 512, 1024, 2048)
LENGTH_BANDS = (("1-128", 0, 128), ("129-256", 128, 256), ("257-512", 256, 512), ("513-1024", 512, 1024),
                ("1025-2048", 1024, 2048), ("2049-3072", 2048, 3072), (">3072", 3072, None))
SPAN_BANDS = (("1-32", 0, 32), ("33-64", 32, 64), ("65-128", 64, 128), ("129-256", 128, 256),
              ("257-512", 256, 512), ("513-1024", 512, 1024), ("1025-2048", 1024, 2048), (">2048", 2048,
                                                                                          None))


def pair_to_block_key(pair: tuple[int, int], block_size: int = 16) -> tuple[int, int]:
    """s=i+j; t=floor((s-1)/2)-i; b=floor(t/B), with i<j."""
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    i, j = pair
    if i >= j:
        raise ValueError("pair_to_block_key expects i<j")
    s = i + j
    return s, ((s - 1) // 2 - i) // block_size


def _pair_set(pairs: Iterable, length: int, context: str, multiple: bool = False) -> set[tuple[int, int]]:
    # Candidate producers can encounter the same edge through several routes.
    # Deduplicate candidates explicitly; predictions and references stay strict.
    if multiple:
        pairs = list({tuple(sorted(pair)) for pair in pairs})
    return set(validate_pairs(pairs, length, context=context, allow_multiple_partners=multiple))


def _region_anchor_set(anchors: Iterable, length: int) -> set[tuple[int, int]]:
    """Deduplicate oriented regions without treating them as unordered edges."""
    result: set[tuple[int, int]] = set()
    for anchor in anchors:
        try:
            valid_shape = len(anchor) == 2
        except TypeError:
            valid_shape = False
        if not valid_shape:
            raise ValueError("retrieved region anchors must have two integer indices")
        if any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in anchor):
            raise ValueError("retrieved region anchors must have integer indices")
        i, j = map(int, anchor)
        if not 0 <= i < j < length:
            raise ValueError("retrieved region anchors must satisfy 0 <= i < j < L")
        result.add((i, j))
    return result


def _counts(gold: set, predicted: set) -> dict[str, Any]:
    tp = len(gold & predicted)
    fp, fn = len(predicted - gold), len(gold - predicted)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not gold else 0.0)
    recall = tp / len(gold) if gold else None
    denominator = 2 * tp + fp + fn
    f1 = 2 * tp / denominator if denominator else 1.0
    return {
        "n_true": len(gold),
        "n_pred": len(predicted),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def isolated_pairs(pairs: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Edges without either directly stacked antiparallel neighbor."""
    return {(i, j) for i, j in pairs if (i - 1, j + 1) not in pairs and (i + 1, j - 1) not in pairs}


def _mean(values: Iterable) -> float | None:
    present = [float(v) for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _in_band(value: int, low: int, high: int | None) -> bool:
    return value > low and (high is None or value <= high)


def per_record_metrics(record: RNARecord,
                       pred_pairs: Iterable,
                       pool_block_keys: Iterable,
                       selected_pairs: Iterable,
                       block_size: int = 16,
                       far_thresholds: tuple[int, ...] = FAR_THRESHOLDS,
                       retrieved_regions: Iterable | None = None,
                       region_width: int = 5) -> dict[str, Any]:
    """Evaluate one labeled RNA and enforce the sparse pipeline's ceiling.

    pool_block_keys must be the blocks actually proposed without labels;
    selected_pairs must contain the actual candidates scored by the decoder.
    Scores never add missed true pairs to either candidate set.

    `isolated` scores the isolated motifs in reference and predicted structures.
    `isolated_reference_pair_recall` separately measures recovery of reference
    singleton edges irrespective of extra predicted neighbors.

    retrieved_regions are geometric anchors of same-axis windows, not predicted
    pairs. Their direct true-pair coverage is measured separately. Full-block
    expansion can add true pairs outside those windows, while pool truncation
    can remove them, so region_recall is NOT part of the pool/selected ceiling.
    """
    if record.metadata.get("labels_available") is False:
        raise ValueError("FASTA inference records have no reference labels")
    if isinstance(block_size, bool) or not isinstance(block_size, Integral) or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    length = record.length
    gold = _pair_set(record.pairs, length, "reference")
    predicted = _pair_set(pred_pairs, length, "predictions")
    selected = _pair_set(selected_pairs, length, "selected candidates", multiple=True)
    blocks: set[tuple[int, int]] = set()
    pool_candidate_count = 0
    for key in pool_block_keys:
        if len(key) != 2 or any(isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) for x in key):
            raise ValueError("pool block keys must be integer (axis, block) tuples")
        s, b = map(int, key)
        if (s, b) in blocks:
            continue
        axis_size = (s - 1) // 2 - max(0, s - length + 1) + 1
        if not (1 <= s <= 2 * length - 3) or b < 0 or b * block_size >= axis_size:
            raise ValueError(f"invalid pool block {(s, b)} for length {length}")
        blocks.add((s, b))
        pool_candidate_count += min(block_size, axis_size - b * block_size)
    if not predicted.issubset(selected):
        raise ValueError("predictions contain an edge outside actual selected candidates")
    if any(pair_to_block_key(pair, block_size) not in blocks for pair in selected):
        raise ValueError("selected candidates contain an edge outside proposed pool blocks")
    if region_width != 5:
        raise ValueError("Region coverage uses the v0.2 width-5 same-axis definition")
    anchors = None if retrieved_regions is None else _region_anchor_set(retrieved_regions, length)
    region_recovered = None
    positive_anchor_count = None
    if anchors is not None:
        positive_anchors = {(p - r, q + r)
                            for p, q in gold
                            for r in range(region_width) if 0 <= p - r and q + r < length}
        positive_anchor_count = len(anchors & positive_anchors)
        region_recovered = {(p, q)
                            for p, q in gold if any((p - r, q + r) in anchors for r in range(region_width))}

    def score(g: set, p: set) -> dict[str, Any]:
        result = _counts(g, p)
        pool_hits = sum(pair_to_block_key(pair, block_size) in blocks for pair in g)
        selected_hits = len(g & selected)
        result.update(pool_hits=pool_hits,
                      selected_hits=selected_hits,
                      pool_recall=pool_hits / len(g) if g else None,
                      selected_recall=selected_hits / len(g) if g else None,
                      region_hits=len(g & region_recovered) if region_recovered is not None else None,
                      region_recall=len(g & region_recovered) /
                      len(g) if g and region_recovered is not None else None)
        if result["tp"] > selected_hits or selected_hits > pool_hits:
            raise AssertionError("candidate recall ceilings violated")
        return result

    all_scores = score(gold, predicted)
    spans = {}
    for name, low, high in SPAN_BANDS:
        spans[name] = score({e
                             for e in gold if _in_band(e[1] - e[0], low, high)},
                            {e
                             for e in predicted if _in_band(e[1] - e[0], low, high)})
    far = {}
    for threshold in far_thresholds:
        if not isinstance(threshold, Integral) or threshold < 0:
            raise ValueError("far thresholds must be nonnegative integers")
        far[f">{int(threshold)}"] = score({e
                                           for e in gold if e[1] - e[0] > threshold},
                                          {e
                                           for e in predicted if e[1] - e[0] > threshold})
    sequence = record.sequence.upper()
    noncanonical = lambda e: sequence[e[0]] + sequence[e[1]] not in CANONICAL_PAIRS
    noncanonical_score = score({e
                                for e in gold if noncanonical(e)}, {e
                                                                    for e in predicted if noncanonical(e)})
    gold_isolated = isolated_pairs(gold)
    isolated_score = score(gold_isolated, isolated_pairs(predicted))
    paired_gold_nt = {i for pair in gold for i in pair}
    paired_pred_nt = {i for pair in predicted for i in pair}
    # Full-reference nucleotide labels, not absence from a candidate graph.
    truly_unpaired = set(range(length)) - paired_gold_nt
    predicted_unpaired = set(range(length)) - paired_pred_nt
    unpaired = _counts(truly_unpaired, predicted_unpaired)
    paired_missing_candidate = paired_gold_nt - {i for edge in gold & selected for i in edge}
    empty = not gold
    length_band = next((name for name, lo, hi in LENGTH_BANDS if _in_band(length, lo, hi)), "0")
    return {
        "schema_version":
        2,
        "id":
        record.id,
        "group":
        record.group,
        "source":
        record.source,
        "length":
        length,
        "length_band":
        length_band,
        **all_scores, "all":
        all_scores,
        "span_bands":
        spans,
        "far":
        far,
        "noncanonical":
        noncanonical_score,
        "isolated":
        isolated_score,
        "isolated_reference_pair_recall":
        len(gold_isolated & predicted) / len(gold_isolated) if gold_isolated else None,
        "unpaired_nt":
        unpaired,
        "paired_nt_with_missing_true_candidate":
        len(paired_missing_candidate),
        "empty_reference":
        empty,
        "empty_reference_fp":
        len(predicted) if empty else 0,
        "candidate_counts": {
            "pool_blocks": len(blocks),
            "pool_pairs": pool_candidate_count,
            "selected_pairs": len(selected),
            "predicted_pairs": len(predicted),
            "selected_pairs_per_nt": len(selected) / length if length else 0.0
        },
        "retrieved_regions": {
            "region_width": region_width,
            "anchors": len(anchors) if anchors is not None else None,
            "positive_anchors": positive_anchor_count,
            "true_pairs_covered": len(region_recovered) if region_recovered is not None else None,
            "anchor_precision": positive_anchor_count / len(anchors) if anchors else None
        },
        "coverage": {
            "region_recall": all_scores["region_recall"],
            "pool_recall": all_scores["pool_recall"],
            "selected_recall": all_scores["selected_recall"],
            "final_recall": all_scores["recall"],
            "ceilings_valid": True
        },
        "definitions": {
            "noncanonical": "base letters outside AU/UA/GC/CG/GU/UG, without T-to-U rewriting",
            "isolated": "exact isolated-motif sets; reference-edge recall is separately reported",
            "region_coverage":
            "true G pairs covered directly by retrieved width-5 same-axis windows; not point-anchor accuracy",
            "region_vs_pool":
            "full-block expansion and pool truncation prevent a fixed ordering between region_recall and pool_recall",
            "groups": "metadata isolation groups, not certified biological families"
        }
    }


def _summary(rows: list[dict], *, ignore_empty_f1: bool = False) -> dict[str, Any]:
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    gold = tp + fn
    pred = tp + fp
    denominator = 2 * tp + fp + fn
    has_coverage = bool(rows) and all("pool_hits" in r for r in rows)
    pool_hits = sum(r.get("pool_hits", 0) for r in rows)
    selected_hits = sum(r.get("selected_hits", 0) for r in rows)
    has_regions = bool(rows) and all(r.get("region_hits") is not None for r in rows)
    region_hits = sum(r.get("region_hits") or 0 for r in rows)
    f1_rows = [r for r in rows if r["n_true"] > 0] if ignore_empty_f1 else rows
    return {
        "n_records": len(rows),
        "n_records_with_truth": sum(r["n_true"] > 0 for r in rows),
        "n_true": gold,
        "n_pred": pred,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": tp / pred if pred else (1.0 if not gold else 0.0),
        "micro_recall": tp / gold if gold else None,
        "micro_f1": (2 * tp / denominator if denominator else 1.0) if rows else None,
        "macro_f1": _mean(r["f1"] for r in f1_rows),
        "macro_f1_all_records": _mean(r["f1"] for r in rows),
        "macro_precision": _mean(r["precision"] for r in rows),
        "macro_recall": _mean(r["recall"] for r in rows),
        "pool_hits": pool_hits if has_coverage else None,
        "selected_hits": selected_hits if has_coverage else None,
        "pool_recall": pool_hits / gold if gold and has_coverage else None,
        "selected_recall": selected_hits / gold if gold and has_coverage else None,
        "region_hits": region_hits if has_regions else None,
        "region_recall": region_hits / gold if gold and has_regions else None,
        "macro_region_recall": _mean(r.get("region_recall") for r in rows),
        "macro_pool_recall": _mean(r.get("pool_recall") for r in rows),
        "macro_selected_recall": _mean(r.get("selected_recall") for r in rows)
    }


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate guaranteed per-record schemas without treating empty recall as 0."""
    overall = _summary(rows)
    groups: dict[str, list] = defaultdict(list)
    source_rows: dict[str, list] = defaultdict(list)
    length_rows: dict[str, list] = defaultdict(list)
    source_length_rows: dict[str, list] = defaultdict(list)
    for row in rows:
        # Unknown groups stay record-specific; never merge all missing metadata.
        group_key = row.get("group") if row.get("group") is not None else f"__record__:{row['id']}"
        groups[group_key].append(row)
        source_rows[row["source"]].append(row)
        length_rows[row["length_band"]].append(row)
        source_length_rows[f"{row['source']}|{row['length_band']}"].append(row)
    group_scores = [_summary(values)["macro_f1"] for values in groups.values()]
    long_rows = [row for row in rows if row["length"] > 2048]
    long_summary = _summary(long_rows)
    long_groups: dict[str, list] = defaultdict(list)
    for row in long_rows:
        long_groups[row.get("group") or f"__record__:{row['id']}"].append(row)
    span_names = [name for name, _, _ in SPAN_BANDS]
    far_names = sorted({key
                        for row in rows
                        for key in row["far"]} if rows else {f">{t}"
                                                             for t in FAR_THRESHOLDS},
                       key=lambda key: int(key[1:]))
    span = {
        key: _summary([row["span_bands"][key] for row in rows], ignore_empty_f1=True)
        for key in span_names
    }
    far = {
        key: _summary([row["far"][key] for row in rows if key in row["far"]], ignore_empty_f1=True)
        for key in far_names
    }
    empty_rows = [row for row in rows if row["empty_reference"]]
    candidates = {
        name: sum(row["candidate_counts"][name] for row in rows)
        for name in ("pool_blocks", "pool_pairs", "selected_pairs", "predicted_pairs")
    }
    total_length = sum(row["length"] for row in rows)
    candidates[
        "selected_pairs_per_nt"] = candidates["selected_pairs"] / total_length if total_length else None
    region_rows = [
        row["retrieved_regions"] for row in rows
        if row.get("retrieved_regions", {}).get("anchors") is not None
    ]
    n_region_anchors = sum(row["anchors"] for row in region_rows)
    n_positive_regions = sum(row["positive_anchors"] for row in region_rows)
    return {
        "schema_version": 2,
        **overall, "all": overall,
        "long_macro_f1": long_summary["macro_f1"],
        "long": long_summary,
        "group_equal_macro_f1": _mean(group_scores),
        "n_groups": len(groups),
        "long_group_equal_macro_f1": _mean(_summary(values)["macro_f1"] for values in long_groups.values()),
        "long_n_groups": len(long_groups),
        "by_source": {
            k: _summary(v)
            for k, v in sorted(source_rows.items())
        },
        "by_length": {
            k: _summary(v)
            for k, v in sorted(length_rows.items())
        },
        "by_source_length": {
            k: _summary(v)
            for k, v in sorted(source_length_rows.items())
        },
        "span_bands": span,
        "far": far,
        "noncanonical": _summary([r["noncanonical"] for r in rows], ignore_empty_f1=True),
        "isolated": _summary([r["isolated"] for r in rows], ignore_empty_f1=True),
        "isolated_reference_pair_macro_recall": _mean(r["isolated_reference_pair_recall"] for r in rows),
        "unpaired_nt": _summary([r["unpaired_nt"] for r in rows]),
        "empty_reference": {
            "n_records": len(empty_rows),
            "n_records_with_predictions": sum(r["n_pred"] > 0 for r in empty_rows),
            "false_positive_pairs": sum(r["n_pred"] for r in empty_rows)
        },
        "candidate_counts": candidates,
        "retrieved_regions": {
            "records_with_region_metrics": len(region_rows),
            "anchors": n_region_anchors,
            "positive_anchors": n_positive_regions,
            "micro_anchor_precision": n_positive_regions / n_region_anchors if n_region_anchors else None
        },
        "ceilings_valid": all(r["coverage"]["ceilings_valid"] for r in rows),
        "definitions": {
            "primary": "RNA-equal macro-F1 over all evaluated labeled records",
            "empty_truth": "F1 is 1 iff no predictions; recall is null and excluded from recall means",
            "stratum_macro_f1":
            "span/far/noncanonical/isolated macro-F1 excludes records without stratum truth; micro precision includes their false positives",
            "group_equal": "mean of within-isolation-group RNA macro-F1; not cross-family certification",
            "region_recall":
            "direct window coverage of actual truth pairs; it may be above or below pool_recall",
            "isolated": "exact isolated-motif sets; reference-edge recall reported separately"
        }
    }
