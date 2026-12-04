"""AxisFold training, evaluation and single-RNA prediction with a fixed zero cutoff."""
import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT.parent
BUNDLED_BEST = ROOT / "weights" / "best.pt"
DEFAULT_RUN_ROOT = BUNDLE / "runs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@contextmanager
def run_lock(run):
    """Release automatically on process exit, including abnormal termination."""
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".run.lock").open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Another process is using {run}") from exc
        yield


def verify_data(cfg):
    manifest = read_json(ROOT / "config/data_manifest.json")
    for split, filename in cfg["data"].items():
        if sha256(filename) != manifest["sha256"][split]:
            raise ValueError(f"Data integrity check failed for {filename}")
    return manifest["records"]


def verify_bundled_checkpoint():
    info = read_json(ROOT / "weights/manifest.json")
    if sha256(BUNDLED_BEST) != info["sha256"]:
        raise ValueError("Bundled best checkpoint failed its SHA-256 check")
    return info


def verify_rfam_data():
    info = read_json(ROOT / "config/data_manifest.json")["rfam1403"]
    path = BUNDLE / info["path"]
    if sha256(path) != info["sha256"]:
        raise ValueError(f"Data integrity check failed for {path}")
    return path, info["records"]


def evaluate(run, checkpoint, device, limit=0):
    from rna_axis.data import load_records
    from rna_axis.evaluate import evaluate_records
    from rna_axis.geometry import DECODE_THRESHOLD
    from rna_axis.pipeline import pipeline_from_checkpoint
    from rna_axis.utils import resolve_device, write_json

    pipeline, saved = pipeline_from_checkpoint(checkpoint, resolve_device(device))
    if saved["protocol"]["debug_run"] != bool(limit):
        raise ValueError("Checkpoint and evaluation mode do not match")
    # Resolve shared data through the packaged config; checkpoint bytes stay unchanged.
    data = read_json(ROOT / "config/inference.json")["data"]
    expected = verify_data({"data": data})
    results = {"formal": not bool(limit), "fixed_threshold": DECODE_THRESHOLD,
               "checkpoint_sha256": sha256(checkpoint), "records": {}, "fixed": {}}
    for split in ("val", "test"):
        records = load_records(data[split], data["components"], limit=limit)
        if not limit and len(records) != expected[split]:
            raise ValueError(f"Incomplete {split} split")
        summary, _ = evaluate_records(pipeline, records, run / "evaluation" / split)
        results["records"][split] = len(records)
        results["fixed"][split] = {key: summary[key] for key in ("macro_f1", "micro_f1")}
        del records, _
    write_json(run / "results.json", results)
    print(json.dumps(results, indent=2), flush=True)


def predict_pairs(pipeline, sequence):
    import torch
    from rna_axis.geometry import greedy_matching

    with torch.no_grad():
        state = pipeline.forward(sequence)
        return greedy_matching(state.candidates, state.scores, len(sequence))


def predict(sequence, checkpoint, device):
    from rna_axis.geometry import DECODE_THRESHOLD
    from rna_axis.pipeline import pipeline_from_checkpoint
    from rna_axis.utils import resolve_device

    pipeline, _ = pipeline_from_checkpoint(checkpoint, resolve_device(device))
    pairs = predict_pairs(pipeline, sequence)
    print(json.dumps({"length": len(sequence), "coordinate_base": 0,
                      "threshold": DECODE_THRESHOLD, "pairs": pairs}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "train", "resume", "evaluate", "predict", "smoke"])
    parser.add_argument("--device", help="cuda, cuda:0, cpu or auto")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--sequence", help="RNA sequence for the predict action")
    parser.add_argument("--predictions", type=Path, help="Score a saved bpRNA-1m test prediction file")
    args = parser.parse_args()
    if args.action == "predict":
        args.sequence = "".join((args.sequence or "").split()).upper()
        if not args.sequence:
            parser.error("predict requires a nonempty --sequence")
    elif args.sequence is not None:
        parser.error("--sequence is only used by predict")
    if args.predictions is not None:
        if args.action != "evaluate" or any(x is not None for x in (args.device, args.threads, args.run_dir)):
            parser.error("Use --predictions with evaluate alone to score saved bpRNA-1m predictions")
        args.predictions = args.predictions.resolve()
    if args.run_dir is not None:
        args.run_dir = args.run_dir.resolve()
        if args.run_dir.is_relative_to(BUNDLE) and DEFAULT_RUN_ROOT not in args.run_dir.parents:
            parser.error("Use a subdirectory of runs/ or a directory outside the repository")
    os.chdir(ROOT)
    cfg = read_json(ROOT / "config/inference.json")
    if args.predictions is not None:
        from rna_axis.benchmark import bprna_scores, records
        path = Path(cfg["data"]["test"])
        manifest = read_json(ROOT / "config/data_manifest.json")
        if sha256(path) != manifest["sha256"]["test"]:
            raise ValueError(f"Data integrity check failed for {path}")
        refs = {r["id"]: r for r in records(path)}
        if len(refs) != manifest["records"]["test"]:
            raise ValueError("Incomplete bpRNA-1m test set")
        print(json.dumps(bprna_scores(refs, records(args.predictions)), indent=2))
        return
    if args.action == "verify":
        print(json.dumps({"experiment": "AxisFold", "verified_records": verify_data(cfg),
                          "rfam1403_records": verify_rfam_data()[1],
                          "best_checkpoint": verify_bundled_checkpoint()}, indent=2))
        return
    from rna_axis.utils import resolve_device, set_threads
    if os.name == "nt" and args.action != "predict":
        from rna_axis.windows_qos import enable_default
        enable_default()
    device = args.device or cfg["train"]["device"]
    resolve_device(device)
    threads = args.threads if args.threads is not None else cfg["train"]["threads"]
    if threads < 1:
        parser.error("threads must be positive")
    set_threads(threads)
    smoke = args.action == "smoke"
    run = args.run_dir or DEFAULT_RUN_ROOT / ("smoke" if smoke else "axisfold_seed17")
    if args.action in ("predict", "evaluate"):
        checkpoint = run / "best.pt"
        if args.run_dir is None and not checkpoint.exists():
            verify_bundled_checkpoint()
            checkpoint = BUNDLED_BEST
            run = DEFAULT_RUN_ROOT / "bundled_best"
        if not checkpoint.is_file():
            parser.error(f"Missing best checkpoint: {checkpoint}")
        if args.action == "predict":
            predict(args.sequence, checkpoint, device)
        else:
            with run_lock(run):
                evaluate(run, checkpoint, device)
        return
    counts = verify_data(cfg)
    with run_lock(run):
        execute(args.action, cfg, counts, run, threads, device, smoke)


def execute(action, cfg, counts, run, threads, device, smoke):
    import torch
    from rna_axis.train import train
    from rna_axis.utils import load_checkpoint
    previous = run / "last.pt"
    if action == "resume":
        saved = load_checkpoint(previous)
        if saved["protocol"]["debug_run"]:
            raise ValueError("Use a formal checkpoint to resume full training")
    elif any(path.name != ".run.lock" for path in run.iterdir()):
        raise FileExistsError(f"{run} already contains files; use resume or a fresh --run-dir")
    cfg["train"].update(device=device, threads=threads)
    if smoke:
        cfg["train"].update(epochs=2, retrieval_warmup_epochs=1)
    result = train(cfg,
                   run,
                   device,
                   previous if action == "resume" else None,
                   limit_train=4 if smoke else 0,
                   limit_val=2 if smoke else 0)
    if result["interrupted"]:
        raise SystemExit(130)
    expected_updates = cfg["train"]["epochs"] * ((
        (4 if smoke else counts["train"]) + cfg["train"]["accumulate"] - 1) // cfg["train"]["accumulate"])
    if result["global_updates"] != expected_updates or not (run / "best.pt").is_file():
        raise RuntimeError("Training did not reach its expected final update and best checkpoint")
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    evaluate(run, run / "best.pt", device, limit=2 if smoke else 0)


if __name__ == "__main__":
    main()
