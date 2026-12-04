"""Full-pipeline evaluation. No reference structure reaches candidate generation."""
from __future__ import annotations

import time
from pathlib import Path

import torch

from .geometry import DECODE_THRESHOLD, greedy_matching
from .metrics import per_record_metrics, aggregate_metrics
from .utils import write_json, append_jsonl, Timer


@torch.no_grad()
def evaluate_records(pipeline, records, output_dir=None, *, progress_every=50):
    pipeline.model.eval()
    rows = []
    output = Path(output_dir) if output_dir else None
    if output:
        output.mkdir(parents=True, exist_ok=True)
        for filename in ("per_rna.jsonl", "predictions.jsonl"):
            (output / filename).write_text("", encoding="utf-8")
    start = time.perf_counter()
    for index, record in enumerate(records):
        state = pipeline.forward(record.sequence, measure_time=True)
        candidates, scores = state.candidates, state.scores
        timer = Timer(pipeline.device, True)
        pred = greedy_matching(candidates, scores, record.length)
        decode_seconds = timer.finish()["total_seconds"]
        state.stats["timing"]["decode_seconds"] = decode_seconds
        state.stats["timing"]["total_seconds"] += decode_seconds
        row = per_record_metrics(
            record,
            pred,
            state.pool.keys,
            candidates,
            block_size=pipeline.config["routing"]["block_size"],
            far_thresholds=tuple(pipeline.config["evaluation"]["far_thresholds"]),
            retrieved_regions=state.retrieval.anchors,
            region_width=pipeline.region_width,
        )
        row["compute"] = state.stats
        rows.append(row)
        prediction = {
            "id": record.id,
            "length": record.length,
            "coordinate_base": 0,
            "pairs": [list(map(int, p)) for p in pred],
            "threshold": DECODE_THRESHOLD
        }
        if output:
            append_jsonl(output / "per_rna.jsonl", row)
            append_jsonl(output / "predictions.jsonl", prediction)
        if progress_every and (index + 1) % progress_every == 0:
            print(f"Evaluation {index+1}/{len(records)} ({time.perf_counter()-start:.1f}s)", flush=True)
    summary = aggregate_metrics(rows)
    total_fine = sum(r["compute"]["fine_candidates"] for r in rows)
    total_padded = sum(r["compute"]["fine_padded_positions"] for r in rows)
    total_nt = sum(r["compute"]["length"] for r in rows)
    summary["compute"] = {
        "total_seconds":
        time.perf_counter() - start,
        "total_nt":
        total_nt,
        "fine_candidates":
        total_fine,
        "fine_padded_positions":
        total_padded,
        "fine_padding_positions":
        total_padded - total_fine,
        "fine_padding_ratio":
        total_padded / total_fine if total_fine else 0.0,
        "fine_segments":
        sum(r["compute"]["fine_segments"] for r in rows),
        "fine_bucket_calls":
        sum(r["compute"]["fine_bucket_count"] for r in rows),
        "fine_merge_adjacent":
        True,
        "padding_bound_violations":
        sum(r["compute"]["fine_layout"] == "merged_runs" and (
            (r["compute"]["fine_candidates"] > 0 and r["compute"]["fine_padded_positions"] >= 2 *
             r["compute"]["fine_candidates"]) or
            (r["compute"]["fine_candidates"] == 0 and r["compute"]["fine_padded_positions"] != 0))
            for r in rows),
        "fine_candidates_per_nt":
        total_fine / total_nt if total_nt else 0.0,
        "max_fine_candidates_per_nt":
        max((r["compute"]["fine_candidates_per_nt"] for r in rows), default=0.0),
        "budget_violations":
        sum(r["compute"]["fine_candidates"] > r["compute"]["candidate_budget"] for r in rows),
    }
    summary["evaluation"] = {
        "records":
        len(rows),
        "threshold":
        DECODE_THRESHOLD,
        "oracle_injection":
        False,
    }
    if output:
        write_json(output / "summary.json", summary)
    return summary, rows
