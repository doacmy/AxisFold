"""Score saved predictions using the manuscript's reference sets and bins."""

import json
from bisect import bisect_left
from collections import defaultdict
from math import sqrt
from statistics import stdev


def records(path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def predictions_with_references(refs, predictions):
    seen = set()
    for row in predictions:
        key = row["id"]
        if key not in refs or key in seen:
            raise ValueError(f"Unknown or duplicate prediction ID: {key}")
        seen.add(key)
        ref = refs[key]
        if row.get("status", "ok") != "ok" or row.get("coordinate_base", 0) != 0:
            raise ValueError(f"Expected a successful zero-based prediction for {key}")
        if "length" in row and row["length"] != ref["length"]:
            raise ValueError(f"Sequence length mismatch for {key}")
        if "sequence" in row and row["sequence"] != ref["sequence"]:
            raise ValueError(f"Sequence mismatch for {key}")
        if "sequence_sha256" in row and row["sequence_sha256"] != ref.get("sha256", ref.get("sequence_sha256")):
            raise ValueError(f"Sequence hash mismatch for {key}")
        yield ref, row
    if len(seen) != len(refs):
        raise ValueError(f"Missing predictions for {len(refs) - len(seen)} RNAs")


def checked_pairs(pairs, length):
    result = set()
    for i, j in pairs:
        if type(i) is not int or type(j) is not int or not 0 <= i < j < length:
            raise ValueError(f"Invalid zero-based pair {(i, j)}")
        result.add((i, j))
    return result


def bprna_scores(refs, predictions):
    from .metrics import LENGTH_BANDS, SPAN_BANDS, _counts, _summary

    length_ends = [hi for _, _, hi in LENGTH_BANDS if hi is not None]
    span_ends = [hi for _, _, hi in SPAN_BANDS if hi is not None]
    by_length = defaultdict(list)
    by_span = defaultdict(list)

    def split_by_span(pairs):
        groups = [set() for _ in SPAN_BANDS]
        for i, j in pairs:
            groups[bisect_left(span_ends, j - i)].add((i, j))
        return groups

    all_rows = []
    for ref, row in predictions_with_references(refs, predictions):
        length = ref["length"]
        gold = checked_pairs(ref["pairs"], length)
        pred = checked_pairs(row["pairs"], length)
        counts = _counts(gold, pred)
        all_rows.append(counts)
        by_length[LENGTH_BANDS[bisect_left(length_ends, length)][0]].append(counts)
        for (name, _, _), g, p in zip(SPAN_BANDS, split_by_span(gold), split_by_span(pred)):
            by_span[name].append(_counts(g, p))

    keys = ("n_records", "n_records_with_truth", "n_true", "macro_precision", "macro_recall",
            "macro_f1", "micro_precision", "micro_recall", "micro_f1")

    def summary(rows, positive_only=False):
        metrics = _summary(rows, ignore_empty_f1=positive_only)
        return {key: metrics[key] for key in keys}

    overall = summary(all_rows)
    overall["macro_f1_ci95_half_width"] = 1.96 * stdev(r["f1"] for r in all_rows) / sqrt(len(all_rows))
    return {"overall": overall, "by_length": {name: summary(by_length[name]) for name, _, _ in LENGTH_BANDS},
            "by_span": {name: summary(by_span[name], positive_only=True) for name, _, _ in SPAN_BANDS}}
