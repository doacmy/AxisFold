"""Train with regional retrieval and candidate-pair BCE on the original labels."""
from __future__ import annotations

from collections import Counter, OrderedDict
import copy
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

import gc
from .data import encode_sequence, load_records
from .evaluate import evaluate_records
from .losses import prepare_targets, region_retrieval_loss, pair_loss
from .model import AxisBlockModel
from .pipeline import AxisPipeline, prefetch, assert_drained
from .utils import (append_jsonl, atomic_torch_save, load_checkpoint, resolve_device, seed_everything,
                    set_threads, write_json)


def sampling_probabilities(records):
    """Equal weight per occupied length stratum, then per isolation group.

    This is an explicit training oversampling policy. Validation remains
    unweighted, RNA-equal, and complete unless a debug limit is requested.
    Groups are supplied isolation components, not biological family labels.
    """
    bins = [0 if r.length <= 128 else 1 if r.length <= 512 else 2 if r.length <= 2048 else 3 for r in records]
    keys = [(b, r.group or r.id) for b, r in zip(bins, records)]
    counts = Counter(keys)
    groups_per_bin = Counter(b for b, _ in counts)
    occupied = len(groups_per_bin)
    weights = np.asarray([1 / (occupied * groups_per_bin[b] * counts[(b, g)]) for b, g in keys])
    return weights / weights.sum()


def epoch_order(records, cfg, epoch):
    count = len(records)
    rng = np.random.default_rng(int(cfg["seed"]) + epoch * 104729)
    return rng.choice(len(records), count, replace=True, p=sampling_probabilities(records)).tolist()


def _record_fingerprint(records):
    """Include all fields that affect sampling or reported evaluation strata."""
    digest = hashlib.sha256()
    for record in records:
        payload = [record.id, record.sequence, record.pairs, record.group, record.source]
        digest.update(json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


_RESUME_STATE_VERSION = 4
_RETRIEVAL_TARGET = "region_window_any_pair"
_RESUME_RUNTIME_FIELDS = frozenset({
    "train.device",
    "train.threads",
    "train.checkpoint_every_updates",
    "output.run_dir",
})
_LOSS_NAMES = ("loss", "retrieval", "pair")


class _ReferenceCache:
    """Bounded, CPU-only reference cache; never retains device/autograd state.

    The byte limit applies to cached tensors.
    An oversized individual RNA is prepared for this use without caching it.
    """

    def __init__(self, region_width=5, max_records=128, max_bytes=64 * 1024 * 1024):
        self.region_width = region_width
        self.max_records, self.max_bytes = max_records, max_bytes
        self.entries = OrderedDict()
        self.bytes_used = 0

    def get(self, index, record):
        if index in self.entries:
            entry, size = self.entries.pop(index)
            self.entries[index] = (entry, size)
            return entry
        targets = prepare_targets(record.pairs, record.length, region_width=self.region_width, device="cpu")
        size = sum(t.numel() * t.element_size() for t in (
            targets.original_pairs,
            targets.true_pair_keys,
            targets.positive_anchors,
            targets.positive_region_keys,
        ))
        entry = targets
        if self.max_records > 0 and size <= self.max_bytes:
            while self.entries and (len(self.entries) >= self.max_records
                                    or self.bytes_used + size > self.max_bytes):
                _, (_, removed_size) = self.entries.popitem(last=False)
                self.bytes_used -= removed_size
            self.entries[index] = (entry, size)
            self.bytes_used += size
        return entry


def _config_leaves(config, prefix=""):
    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            yield from _config_leaves(value, name)
        else:
            yield name, value


def _check_resume_config(previous, requested):
    """A resume continues the fixed training plan, including its epoch count."""
    before, after = dict(_config_leaves(previous)), dict(_config_leaves(requested))
    # Earlier standalone checkpoints stored the fixed zero as an explicit setting.
    if before.get("evaluation.threshold") == 0 and "evaluation.threshold" not in after:
        del before["evaluation.threshold"]
    absent = object()
    changed = sorted(
        key for key in before.keys() | after.keys()
        if key not in _RESUME_RUNTIME_FIELDS and before.get(key, absent) != after.get(key, absent))
    if changed:
        raise ValueError(
            "Resume requires unchanged configuration except device, threads, checkpoint frequency, "
            "and output path; changed: " + ", ".join(changed) +
            ". Changing epochs or the training plan requires a new experiment.")


def train(config, run_dir=None, device_name=None, resume=None, limit_train=0, limit_val=0, max_updates=0):
    """Train and save resumable, restricted-loader-compatible checkpoints.

    max_updates is the total optimizer-update ceiling, including resumed steps.
    Resume points are optimizer boundaries; incomplete accumulation is never
    mislabeled as resumable. A Ctrl-C retains the latest completed checkpoint.
    The training plan, epoch count, sampling and evaluation settings are fixed
    on resume. Only device, threads, checkpoint frequency and output path may
    change. A saved pending validation is completed before any further updates,
    even after the final epoch or when max_updates has already been reached.
    """
    start_time = time.perf_counter()
    timing_totals = {"training_seconds": 0.0, "checkpoint_seconds": 0.0, "validation_seconds": 0.0}
    invocation_counts = Counter()
    cfg = copy.deepcopy(config)
    destination = Path(run_dir)
    if device_name:
        cfg["train"]["device"] = device_name
    device = resolve_device(cfg["train"]["device"])
    set_threads(int(cfg["train"]["threads"]))
    seed_everything(int(cfg["seed"]))
    if not resume and (destination / "last.pt").exists():
        raise FileExistsError(f"{destination}/last.pt already exists; use --resume or a new --run-dir")
    checkpoint = load_checkpoint(resume) if resume else None
    if checkpoint is not None:
        if checkpoint.get("resume_state_version") != _RESUME_STATE_VERSION:
            raise ValueError(
                "This checkpoint has incompatible candidate-pair training/resume state; start a new experiment"
            )
        _check_resume_config(checkpoint["config"], cfg)
    records = load_records(cfg["data"]["train"], cfg["data"]["components"], limit=limit_train)
    validation = load_records(cfg["data"]["val"], cfg["data"]["components"], limit=limit_val)
    if not records or not validation:
        raise ValueError("Training and validation must each contain at least one record")
    fingerprints = {"train": _record_fingerprint(records), "validation": _record_fingerprint(validation)}
    if checkpoint is not None and checkpoint.get("protocol", {}).get("fingerprints") != fingerprints:
        raise ValueError(
            "Resume data differ from the checkpoint, including group/source metadata and debug limits")
    invocation_debug = bool(limit_train or limit_val or max_updates)
    debug = invocation_debug or bool(checkpoint and checkpoint.get("protocol", {}).get("debug_run"))
    reference_cache = _ReferenceCache(region_width=5)
    protocol = {
        "training_records":
        len(records),
        "validation_records":
        len(validation),
        "limit_train":
        int(limit_train),
        "limit_val":
        int(limit_val),
        "debug_run":
        debug,
        "debug_current_invocation":
        invocation_debug,
        "selection_metric":
        "validation RNA-equal macro_f1",
        "validation_complete":
        not bool(limit_val),
        "test_used_in_training":
        False,
        "label_policy":
        "all",
        "truncation":
        False,
        "fingerprints":
        fingerprints,
        "fingerprint_fields": ["id", "sequence", "pairs", "group", "source"],
        "resume_policy":
        "fixed plan including epochs; only device, threads, checkpoint frequency and output path may change",
        "sampling":
        "length_group",
        "retrieval_target":
        _RETRIEVAL_TARGET,
        "retrieval_region_width":
        5,
        "retrieval_branches":
        1,
        "retrieval_region_definition":
        "W_w(i,j)={(i+r,j-r):0<=r<w,i+r<j-r}",
        "retrieval_positive_generation":
        "loss-module window OR preparation from G, CPU-cached only for retrieval targets and negative exclusion",
        "retrieval_positive_count":
        "unique OR-positive anchors per RNA, summed across records in each optimizer update",
        "retrieval_score":
        "cosine similarity ranking score, not a calibrated occupancy probability",
        "structural_labels":
        "unexpanded full-reference G for pair loss and evaluation",
        "fine_target":
        "candidate_pair_membership_in_G",
        "fine_loss":
        "span/class-balanced BCE on selected candidate pairs",
        "fine_context":
        "merged adjacent selected blocks",
        "block_ranking":
        "max regional score + 0.05 * log1p(support count)",
        "reference_cache": {
            "device": "cpu",
            "max_records": reference_cache.max_records,
            "max_tensor_bytes": reference_cache.max_bytes
        },
        "timing_scope":
        "train seconds/throughput cover completed optimizer updates, excluding validation and checkpoint writes; checkpoint.jsonl and validation.jsonl record those separately; run summary covers this invocation",
    }
    model = AxisBlockModel(cfg["model"]).to(device)
    parameters = tuple(model.parameters())
    optimizer = torch.optim.AdamW(parameters,
                                  lr=cfg["train"]["learning_rate"],
                                  weight_decay=cfg["train"]["weight_decay"])
    pipeline = AxisPipeline(model, cfg, device)
    gc.collect()
    gc.freeze()
    global_updates, start_epoch, start_position = 0, 0, 0
    best_metric = -1.0
    pending_validation = None
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model_state"])
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        global_updates = int(checkpoint["global_updates"])
        start_epoch = int(checkpoint["next_epoch"])
        start_position = int(checkpoint["next_position"])
        best_metric = float(checkpoint["best_metric"])
        pending_validation = copy.deepcopy(checkpoint.get("pending_validation"))
        torch.set_rng_state(checkpoint["torch_rng_state"].cpu())
        if device.type == "cuda" and checkpoint.get("cuda_rng_states"):
            torch.cuda.set_rng_state_all(checkpoint["cuda_rng_states"])
    order_size = len(records)
    updates_per_epoch = math.ceil(order_size / cfg["train"]["accumulate"])
    planned_updates = int(cfg["train"]["epochs"]) * updates_per_epoch
    if not 0 <= start_epoch <= cfg["train"]["epochs"] or not 0 <= start_position < order_size:
        raise ValueError("Invalid resume cursor for the fixed training plan")
    if start_epoch == cfg["train"]["epochs"] and start_position != 0:
        raise ValueError("A completed training plan must have next_position=0")
    if start_position % cfg["train"]["accumulate"] != 0:
        raise ValueError("Resume cursor is not at an optimizer boundary")
    expected_updates = start_epoch * updates_per_epoch + start_position // cfg["train"]["accumulate"]
    if global_updates != expected_updates:
        raise ValueError("Resume update count and data cursor disagree")
    if pending_validation is not None:
        event_epoch = start_epoch - 1 if start_position == 0 else start_epoch
        if (not isinstance(pending_validation, dict) or pending_validation.get("epoch") != event_epoch
                or pending_validation.get("update") != global_updates
                or event_epoch < cfg["train"]["retrieval_warmup_epochs"]):
            raise ValueError("Invalid pending-validation state in checkpoint")

    # An output-path change should retain an available previously selected
    # model. Never substitute the current last-model weights for that model.
    best_to_preserve = None
    if checkpoint is not None and best_metric >= 0 and Path(resume).resolve().parent != destination.resolve():
        source_best = Path(resume).parent / "best.pt"
        if source_best.is_file():
            candidate_best = load_checkpoint(source_best)
            if (candidate_best.get("best_metric") == best_metric
                    and candidate_best.get("protocol", {}).get("fingerprints") == fingerprints):
                _check_resume_config(candidate_best["config"], cfg)
                best_to_preserve = candidate_best

    # All resume checks, including parameter/optimizer loading, precede writes.
    # A failed resume must not replace the existing run's descriptive files.
    destination.mkdir(parents=True, exist_ok=True)
    write_json(destination / "config.json", cfg)
    write_json(destination / "protocol.json", protocol)
    log_path = destination / "train.jsonl"
    val_log = destination / "validation.jsonl"
    checkpoint_log = destination / "checkpoint.jsonl"
    if not resume:
        log_path.write_text("", encoding="utf-8")
        val_log.write_text("", encoding="utf-8")
        checkpoint_log.write_text("", encoding="utf-8")

    def write_checkpoint(payload, name):
        checkpoint_start = time.perf_counter()
        try:
            atomic_torch_save(payload, destination / name)
        finally:
            seconds = time.perf_counter() - checkpoint_start
            timing_totals["checkpoint_seconds"] += seconds
        append_jsonl(
            checkpoint_log, {
                "update": global_updates,
                "saved_update": payload["global_updates"],
                "filename": name,
                "seconds": seconds,
                "next_epoch": payload["next_epoch"],
                "next_position": payload["next_position"],
                "pending_validation": payload.get("pending_validation") is not None,
            })

    def save(name, next_epoch, next_position):
        write_checkpoint(
            {
                "format": "p2e4f0_df_slim_v1",
                "config": cfg,
                "model_state": model.state_dict(),
                "resume_state_version": _RESUME_STATE_VERSION,
                "optimizer_state": optimizer.state_dict(),
                "global_updates": global_updates,
                "next_epoch": next_epoch,
                "next_position": next_position,
                "best_metric": best_metric,
                "pending_validation": pending_validation,
                "protocol": protocol,
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_states": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }, name)

    # Keep a safe point even for a resume into a new output directory.
    save("last.pt", start_epoch, start_position)
    if best_to_preserve is not None:
        write_checkpoint(best_to_preserve, "best.pt")
    stop = bool(max_updates and global_updates >= max_updates)
    final_summary = None
    interrupted = False

    def finish_validation(next_epoch, next_position):
        nonlocal best_metric, pending_validation, final_summary
        event = pending_validation
        if event is None:
            return
        validation_start = time.perf_counter()
        try:
            summary, _ = evaluate_records(pipeline, validation, progress_every=100)
        finally:
            validation_seconds = time.perf_counter() - validation_start
            timing_totals["validation_seconds"] += validation_seconds
        metric = float(summary["macro_f1"])
        if not math.isfinite(metric):
            raise FloatingPointError("Non-finite validation macro-F1")
        final_summary = summary
        append_jsonl(
            val_log, {
                "epoch": event["epoch"] + 1,
                "update": event["update"],
                "debug_run": debug,
                "complete_validation": protocol["validation_complete"],
                "seconds": validation_seconds,
                "records": len(validation),
                "nt": sum(record.length for record in validation),
                "summary": summary
            })
        write_json(destination / "last_validation.json", summary)
        improved = metric > best_metric
        if improved:
            best_metric = metric
        # The on-disk pending event remains retryable until the completed last
        # checkpoint is atomically replaced. A crash before that commit may
        # repeat this deterministic evaluation, but cannot skip model selection.
        pending_validation = None
        if improved:
            save("best.pt", next_epoch, next_position)
        save("last.pt", next_epoch, next_position)
        print(
            f"validation macro_F1={metric:.6f} best={best_metric:.6f} records={len(validation)} full={protocol['validation_complete']}",
            flush=True)

    try:
        # This deliberately precedes both the epoch loop and the stop check.
        finish_validation(start_epoch, start_position)
        for epoch in range(start_epoch, int(cfg["train"]["epochs"])):
            if stop:
                break
            model.train()
            order = epoch_order(records, cfg, epoch)
            offset = start_position if epoch == start_epoch else 0
            warmup = epoch < cfg["train"]["retrieval_warmup_epochs"]
            optimizer.zero_grad(set_to_none=True)
            pending = 0
            count_sums = Counter()
            loss_rows, retrieval_rows, record_ids = [], [], []
            for position in range(offset, len(order)):
                if pending == 0:
                    # Start after the previous update's writes/validation so
                    # their latency cannot leak into this update's throughput.
                    step_start = time.perf_counter()
                record_index = order[position]
                record = records[record_index]
                seed = int(cfg["seed"]) + epoch * 1000003 + position
                reference = reference_cache.get(record_index, record)
                truth = reference.to(device)
                if warmup:
                    tokens = torch.as_tensor(encode_sequence(record.sequence),
                                             dtype=torch.long,
                                             device=device)
                    encoded = model.encode(tokens)
                    state = None
                else:
                    state = pipeline.forward(record.sequence)
                    encoded = state.encoded
                    if pending + 1 < cfg['train']['accumulate'] and position + 1 < len(order):
                        prefetch(pipeline, records[order[position + 1]].sequence)
                # The typed target keeps original G and retrieval-only window
                # targets separate. Device copies live only for this RNA.
                retrieval_details = region_retrieval_loss(
                    encoded["q"],
                    encoded["k"],
                    truth,
                    region_width=5,
                    seed=seed,
                    negatives=cfg["train"]["negatives"],
                    temperature=cfg["train"]["temperature"],
                    hard_anchors=None if state is None else state.retrieval.anchors,
                )
                loss_r = retrieval_details["loss"]
                loss_p = encoded["h"].sum() * 0
                fine_count = fine_padded = fine_segments = fine_buckets = 0
                if state is not None:
                    loss_p = pair_loss(state.fine_output["logits"], state.valid, state.pair_grid, truth,
                                       record.length)
                    fine_count = state.stats["fine_candidates"]
                    fine_padded = state.stats["fine_padded_positions"]
                    fine_segments = state.stats["fine_segments"]
                    fine_buckets = state.stats["fine_bucket_count"]
                loss = cfg["train"]["retrieval_weight"] * loss_r + cfg["train"]["pair_weight"] * loss_p
                # Sum, then divide by the actual accumulation size. The last
                # partial minibatch is therefore not accidentally underweighted.
                loss.backward()
                pending += 1
                # Detached scalar rows retain no autograd graph. Keep them on
                # device until the update boundary instead of synchronizing
                # once per loss/count for every RNA in an accumulation group.
                loss_rows.append(torch.stack([value.detach() for value in (loss, loss_r, loss_p)]))
                retrieval_rows.append(
                    torch.stack((retrieval_details["positive_regions"].detach(),
                                 retrieval_details["sampled_negatives"].detach())))
                record_ids.append(record.id)
                count_sums["fine_candidates"] += fine_count
                count_sums["fine_padded_positions"] += fine_padded
                count_sums["fine_segments"] += fine_segments
                count_sums["fine_bucket_count"] += fine_buckets
                count_sums["reference_pairs"] += len(record.pairs)
                count_sums["nt"] += record.length
                if pending < cfg["train"]["accumulate"] and position + 1 < len(order):
                    continue
                assert_drained(pipeline)
                gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
                if gradients and pending > 1:
                    torch._foreach_div_(gradients, pending)
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters,
                                                           cfg["train"]["grad_clip"],
                                                           error_if_nonfinite=False)
                losses_for_update = torch.stack(loss_rows).to(dtype=torch.float64)
                # The clipping norm already reduces all gradients. Check it
                # together with every total loss, before optimizer.step; an
                # infinite loss with finite derivatives must still be rejected.
                finite_loss, finite_gradient = torch.stack((
                    torch.isfinite(losses_for_update[:, 0]).all(),
                    torch.isfinite(grad_norm.to(device)),
                )).cpu().tolist()
                if not finite_loss:
                    bad = (~torch.isfinite(losses_for_update[:, 0])).cpu().tolist()
                    bad_records = ", ".join(name for name, failed in zip(record_ids, bad) if failed)
                    raise FloatingPointError(
                        f"Non-finite loss at {bad_records}, epoch {epoch+1}; optimizer step was not applied")
                if not finite_gradient:
                    raise RuntimeError(
                        f"Non-finite gradient norm at epoch {epoch+1}; optimizer step was not applied")
                progress = min(1.0, global_updates / max(1, planned_updates - 1))
                low, high = cfg["train"]["min_learning_rate"], cfg["train"]["learning_rate"]
                learning_rate = low + 0.5 * (high - low) * (1 + math.cos(math.pi * progress))
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                global_updates += 1
                # This single metric transfer also waits for preceding device
                # optimizer work, so the update's wall time includes its step.
                scalars = torch.cat((
                    losses_for_update.sum(0),
                    torch.stack(retrieval_rows).sum(0).to(dtype=torch.float64),
                    grad_norm.detach().reshape(1).to(device=device, dtype=torch.float64),
                )).cpu().tolist()
                training_seconds = time.perf_counter() - step_start
                timing_totals["training_seconds"] += training_seconds
                invocation_counts["records"] += pending
                invocation_counts["nt"] += count_sums["nt"]
                line = {
                    "epoch": epoch + 1,
                    "position": position + 1,
                    "phase": "retrieval_warmup" if warmup else "joint",
                    "update": global_updates,
                    "records": pending,
                    "learning_rate": learning_rate,
                    "grad_norm_before_clip": scalars[len(_LOSS_NAMES) + 2],
                    "seconds": training_seconds,
                    "nt_per_second": count_sums["nt"] / training_seconds if training_seconds > 0 else 0.0,
                    "records_per_second": pending / training_seconds if training_seconds > 0 else 0.0,
                    "loss": {
                        name: scalars[index] / pending
                        for index, name in enumerate(_LOSS_NAMES)
                    },
                    "fine_candidates": int(count_sums["fine_candidates"]),
                    "fine_padded_positions": int(count_sums["fine_padded_positions"]),
                    "fine_segments": int(count_sums["fine_segments"]),
                    "fine_bucket_count": int(count_sums["fine_bucket_count"]),
                    "reference_pairs": int(count_sums["reference_pairs"]),
                    "retrieval_positive_regions": int(scalars[len(_LOSS_NAMES)]),
                    "retrieval_sampled_negatives": int(scalars[len(_LOSS_NAMES) + 1]),
                    "retrieval_target": _RETRIEVAL_TARGET,
                    "retrieval_region_width": 5,
                    "retrieval_branches": 1,
                    "nt": int(count_sums["nt"]),
                    "debug_run": debug
                }
                append_jsonl(log_path, line)
                if global_updates == 1 or global_updates % 25 == 0:
                    print(
                        f"epoch={epoch+1} step={global_updates} phase={line['phase']} loss={line['loss']['loss']:.4f} fine/nt={line['fine_candidates']/line['nt']:.2f} seconds={training_seconds:.3f} nt/s={line['nt_per_second']:.1f} records/s={line['records_per_second']:.3f}",
                        flush=True)
                pending, count_sums = 0, Counter()
                loss_rows, retrieval_rows, record_ids = [], [], []
                epoch_finished = position + 1 == len(order)
                stop = bool(max_updates and global_updates >= max_updates)
                next_epoch, next_position = (epoch + 1, 0) if epoch_finished else (epoch, position + 1)
                needs_validation = not warmup and (stop or (epoch_finished and (
                    (epoch + 1) % cfg["train"]["val_every"] == 0 or epoch + 1 == cfg["train"]["epochs"])))
                pending_validation = {"epoch": epoch, "update": global_updates} if needs_validation else None
                # Mark a due validation BEFORE even a periodic end-of-epoch
                # checkpoint: interruptions immediately after this write must
                # not advance past an unevaluated model on the next invocation.
                if (global_updates % cfg["train"]["checkpoint_every_updates"] == 0 or epoch_finished or stop):
                    save("last.pt", next_epoch, next_position)
                if stop:
                    break
            finish_validation(next_epoch, next_position)
            if stop:
                break
    except KeyboardInterrupt:
        interrupted = True
        print(
            "Interrupted. Resume from the latest completed checkpoint; uncommitted accumulated gradients were discarded.",
            flush=True)
    seconds = time.perf_counter() - start_time
    result = {
        "run_dir":
        str(destination),
        "global_updates":
        global_updates,
        "best_validation_macro_f1":
        best_metric if best_metric >= 0 else None,
        "debug_run":
        debug,
        "interrupted":
        interrupted,
        "seconds":
        seconds,
        "timing": {
            **timing_totals, "other_seconds": max(0.0, seconds - sum(timing_totals.values()))
        },
        "training_records_this_invocation":
        invocation_counts["records"],
        "training_nt_this_invocation":
        invocation_counts["nt"],
        "last_checkpoint":
        str(destination / "last.pt"),
        "best_checkpoint":
        str(destination / "best.pt") if (destination / "best.pt").exists() else None,
        "performance_claim":
        "No claim follows from a debug/smoke run. Evaluate trained models with the frozen protocol."
    }
    write_json(destination / "run_summary.json", result)
    gc.unfreeze()
    return result
