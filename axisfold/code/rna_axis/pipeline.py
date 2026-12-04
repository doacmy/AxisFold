"""Sequence-only routing and fine scoring."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch

from .data import encode_sequence
from .fine_layout import pack_fine_layout, score_fine_layout
from .model import AxisBlockModel
from .retrieval import BoundedRetriever
from .routing import build_block_pool, select_blocks
from .utils import Timer, load_checkpoint


@dataclass
class ForwardState:
    encoded: dict
    retrieval: object
    pool: object
    selected_indices: np.ndarray
    pair_grid: torch.Tensor
    valid: torch.Tensor
    fine_output: dict
    stats: dict

    @property
    def candidates(self) -> np.ndarray:
        return self.pair_grid[self.valid].detach().cpu().numpy().reshape(-1, 2)

    @property
    def scores(self) -> np.ndarray:
        return self.fine_output["logits"][self.valid].detach().float().cpu().numpy()


class AxisPipeline:

    def __init__(self, model: AxisBlockModel, config: dict, device: torch.device):
        self.model, self.config, self.device = model, config, device
        self.region_width = model.region_width
        if self.region_width != 5 or model.region_width != self.region_width:
            raise ValueError("Model and inference require the same single width-5 region definition")
        self.retriever = BoundedRetriever(config["retrieval"], config["routing"]["far_threshold"])

    def forward(self, sequence: str, measure_time: bool = False) -> ForwardState:
        length = len(sequence)
        if length < 1:
            raise ValueError("Empty nucleotide sequences are not supported; empty structures are supported")
        timer = Timer(self.device, measure_time)
        cfg = self.config["routing"]
        if getattr(self, "_scheduled_next", None) is None:
            tokens = torch.as_tensor(encode_sequence(sequence), dtype=torch.long, device=self.device)
            encoded = self.model.encode(tokens)
            timer.mark("encode_seconds")
            result = self.retriever.retrieve(encoded["q"].detach().float().cpu().numpy(),
                                             encoded["k"].detach().float().cpu().numpy())
            timer.mark("retrieval_seconds")
            pool = build_block_pool(result.anchors, result.scores, length, {
                **cfg, "region_width": self.region_width
            })
            timer.mark("pool_seconds")
            indices = select_blocks(pool, length, cfg["budget_per_nt"])
        else:
            if measure_time or not _eligible(self):
                raise RuntimeError("Prefetched RNA must be used during training")
            encoded, result, pool, indices = _take(self, sequence)
        keys = [pool.keys[int(i)] for i in indices]
        selected_costs = pool.costs[indices]
        layout = pack_fine_layout(
            keys,
            length,
            cfg["block_size"],
            self.device,
            arms=pool.arms[indices],
            costs=selected_costs,
        )
        pair_grid, valid = layout.pair_grid, layout.valid
        # This is the exact number of True mask entries, already known on CPU.
        # Avoid a GPU reduction and host synchronization solely for accounting.
        actual = int(selected_costs.sum())
        cap = min(math.floor(cfg["budget_per_nt"] * length), length * (length - 1) // 2)
        if actual > cap:
            raise RuntimeError(f"Candidate budget violated: {actual} > {cap}")
        timer.mark("selection_seconds")
        fine_output = score_fine_layout(self.model, encoded, layout)
        timer.mark("fine_seconds")
        stats = {
            "length": length,
            "coordinate_base": 0,
            "retrieval_semantics": "same_axis_region_any_pair",
            "region_width": self.region_width,
            "retrieval_descriptors_per_position": 1,
            "candidate_budget": cap,
            "fine_candidates": actual,
            "block_ranking": "max regional score + 0.05 * log1p(region support count)",
            "fine_candidates_per_nt": actual / length,
            "fine_grid_positions": int(valid.numel()),
            **layout.stats,
            "selected_blocks": len(keys),
            "selected_axes": len({s
                                  for s, _ in keys}),
            "pool_blocks": len(pool.keys),
            "pool_axes": len({s
                              for s, _ in pool.keys}),
            "retrieval": result.stats,
            "routing": pool.stats,
            "timing": timer.finish(),
            "oracle_injection": False,
        }
        return ForwardState(encoded, result, pool, indices, pair_grid, valid, fine_output, stats)


from concurrent.futures import ThreadPoolExecutor
import atexit
import threading
import weakref

_pool = None
_lock = threading.Lock()
_pipelines = weakref.WeakSet()


def _eligible(pipe):
    return (pipe.device.type == 'cuda' and pipe.model.training and torch.is_grad_enabled())


def _versions(pipe):
    return tuple(p._version for p in pipe.model.parameters())


def _executor():
    global _pool
    with _lock:
        if _pool is None:
            _pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rna_route_ahead')
        return _pool


def _route(pipe, q, k, length):
    # Pure host work, independent of labels, CUDA, and global random generators.
    result = pipe.retriever.retrieve(q, k)
    cfg = pipe.config['routing']
    pool = build_block_pool(result.anchors, result.scores, length, {**cfg, 'region_width': pipe.region_width})
    indices = select_blocks(pool, length, cfg['budget_per_nt'])
    return result, pool, indices


def prefetch(pipe, sequence):
    if not _eligible(pipe):
        return False
    if getattr(pipe, '_scheduled_next', None) is not None:
        raise RuntimeError('A prefetched RNA must be consumed before another is scheduled')
    if not sequence:
        raise ValueError('Empty nucleotide sequences are not supported')
    # Current RNA's entire fine forward precedes this encoder, preserving global
    # dropout RNG order. Current losses use an explicitly seeded local generator.
    tokens = torch.as_tensor(encode_sequence(sequence), dtype=torch.long, device=pipe.device)
    encoded = pipe.model.encode(tokens)
    q = encoded['q'].detach().float().cpu().numpy()
    k = encoded['k'].detach().float().cpu().numpy()
    future = _executor().submit(_route, pipe, q, k, len(sequence))
    pipe._scheduled_next = (sequence, encoded, future, _versions(pipe))
    _pipelines.add(pipe)
    return True


def _take(pipe, sequence):
    scheduled = pipe._scheduled_next
    pipe._scheduled_next = None
    expected, encoded, future, versions = scheduled
    if sequence != expected or _versions(pipe) != versions:
        future.cancel()
        raise RuntimeError('Prefetched RNA/order/parameter version changed before consumption')
    result, pool, indices = future.result()
    return encoded, result, pool, indices


def assert_drained(pipe):
    if getattr(pipe, '_scheduled_next', None) is not None:
        raise RuntimeError('CPU lookahead cannot cross an optimizer update boundary')


def shutdown():
    global _pool
    with _lock:
        pool, _pool = _pool, None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)
    for pipe in list(_pipelines):
        pipe._scheduled_next = None
    _pipelines.clear()


atexit.register(shutdown)


def pipeline_from_checkpoint(path, device):
    checkpoint = load_checkpoint(path)
    cfg = checkpoint["config"]
    model = AxisBlockModel(cfg["model"])
    model.load_state_dict(checkpoint["model_state"])
    return AxisPipeline(model.to(device).eval(), cfg, device), checkpoint
