"""Evaluate AxisFold or saved predictions on the masked Rfam 15.1 benchmark."""

import argparse
import json
from pathlib import Path
from statistics import mean

from run import BUNDLED_BEST, predict_pairs, verify_bundled_checkpoint, verify_rfam_data
from rna_axis.benchmark import checked_pairs, predictions_with_references, records


def infer(references, device):
    from rna_axis.pipeline import pipeline_from_checkpoint
    from rna_axis.utils import resolve_device, set_threads

    verify_bundled_checkpoint()
    set_threads(2)
    pipeline, _ = pipeline_from_checkpoint(BUNDLED_BEST, resolve_device(device))
    for ref in references:
        yield {"id": ref["id"], "pairs": predict_pairs(pipeline, ref["sequence"])}


def masked_pairs(pairs, mask):
    return {(i, j) for i, j in checked_pairs(pairs, len(mask)) if mask[i] == mask[j] == "1"}


def summarize(refs, predictions):
    scores = {"Published": [], "Predicted": []}
    for ref, row in predictions_with_references(refs, predictions):
        mask = ref["score_mask"]
        gold = masked_pairs(ref["pairs"], mask)
        pred = masked_pairs(row["pairs"], mask)
        total = len(gold) + len(pred)
        f1 = 2 * len(gold & pred) / total if total else 1.0
        provenance = ref["family_structure_provenance"].split(";", 1)[0].strip()
        scores[provenance].append(f1)
    scores["All"] = scores["Published"] + scores["Predicted"]
    return {group: {"records": len(values), "macro_f1": mean(values)} for group, values in scores.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--predictions", type=Path, help="Score an existing predictions JSONL file")
    mode.add_argument("--device", help="Run the bundled checkpoint on cpu (default) or cuda")
    args = parser.parse_args()
    reference_path, count = verify_rfam_data()
    refs = {r["id"]: r for r in records(reference_path)}
    if len(refs) != count:
        raise ValueError(f"Expected {count} distinct reference IDs")
    predictions = records(args.predictions) if args.predictions else infer(refs.values(), args.device or "cpu")
    print(json.dumps(summarize(refs, predictions), indent=2))


if __name__ == "__main__":
    main()
