"""Merge adjacent selected blocks on each axis, in O(K + M) for K blocks and M valid positions.
Power-of-two CNN buckets preserve canonical pair order and use fewer than 2M positions for M > 0.
"""
from __future__ import annotations

from dataclasses import dataclass
import operator
from typing import Any

import numpy as np
import torch
from torch import Tensor


@dataclass
class FineBucket:
    """One rectangular CNN batch and its canonical flat-position mapping.

    ``pairs`` is int64 [N,P,2], ``valid`` is bool [N,P], and
    the two flat index lists address valid positions. Only valid positions participate
    in the mapping; padding pairs and mapping indices are safe zeros.
    """

    pairs: Tensor
    valid: Tensor
    flat_valid_indices: Tensor
    flat_canonical_indices: Tensor


@dataclass
class FineLayout:
    """Canonical candidates, computational buckets, and CPU cost statistics.

    ``fine_padded_positions`` counts *all* positions actually passed through
    CNN buckets, including padding. ``fine_padding_ratio`` is padded/valid
    (0.0 for an empty layout), not padding/valid. ``fine_bucket_sizes`` lists
    the bucket widths; merged widths are ascending powers of two. Segment
    lengths are actual valid lengths, so a terminal partial block is not
    counted as a full B positions. Empty layouts have no buckets.
    """

    pair_grid: Tensor
    valid: Tensor
    buckets: list[FineBucket]
    stats: dict[str, Any]


def _index(value, name: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, not bool")
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _cpu_int_array(value, name: str) -> np.ndarray:
    if isinstance(value, Tensor) and value.device.type != "cpu":
        raise ValueError(f"{name} must be CPU geometry; device tensors would require a synchronization")
    try:
        array = np.asarray(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer array") from exc
    if array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array")
    if array.dtype.kind == "u" and np.any(array > np.iinfo(np.int64).max):
        raise ValueError(f"{name} contains an index outside int64")
    return array.astype(np.int64, copy=False)


def _validated_keys(keys, length: int, block_size: int):
    # np.asarray([]) has float dtype; accept the conventional empty sequence
    # explicitly, without accepting nonempty fractional or Boolean indices.
    if isinstance(keys, Tensor) and keys.device.type != "cpu":
        raise ValueError("keys must be CPU geometry")
    try:
        raw = np.asarray(keys)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("keys must have shape [K,2] with integer indices") from exc
    if raw.size == 0:
        if raw.shape not in {(0, ), (0, 2)}:
            raise ValueError("keys must have shape [K,2]")
        return np.empty((0, 2), dtype=np.int64)
    array = _cpu_int_array(raw, "keys")
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("keys must have shape [K,2]")
    axes, blocks = array[:, 0], array[:, 1]
    if (length < 2 or np.any(axes < 1) or np.any(axes > 2 * length - 3) or np.any(blocks < 0)):
        raise ValueError("keys contain an invalid axis or negative block")
    axis_lengths = (axes - 1) // 2 - np.maximum(0, axes - (length - 1)) + 1
    # Check the quotient before multiplying blocks by B, so an enormous
    # invalid block index cannot overflow into apparently valid geometry.
    if np.any(blocks > (axis_lengths - 1) // block_size):
        raise ValueError("keys contain a block outside its valid axis")
    if not np.all((axes[1:] > axes[:-1]) | ((axes[1:] == axes[:-1]) & (blocks[1:] > blocks[:-1]))):
        raise ValueError("Routing must supply unique keys in canonical order")
    return array


def _group_runs(lengths):
    """Emit ascending bucket widths, with runs in original order in each.

    Each comparison pass discards all runs that fit. A run of length n
    takes at most 1 + ceil(log2(n)) comparisons, charged to its n positions.
    """
    remaining = np.arange(len(lengths), dtype=np.intp)
    width = 1 << (int(lengths.min()) - 1).bit_length()
    groups = []
    padded_widths = np.empty_like(lengths)
    while remaining.size:
        fits = lengths[remaining] <= width
        group = remaining[fits]
        if group.size:
            groups.append((width, group))
            padded_widths[group] = width
        remaining = remaining[~fits]
        width *= 2
    return groups, padded_widths


def _geometry(keys: np.ndarray, length: int, block_size: int, arms, costs):
    geometry = _cpu_int_array(arms, "arms")
    counts = _cpu_int_array(costs, "costs")
    if geometry.shape != (len(keys), 4) or counts.shape != (len(keys), ):
        raise ValueError("arms and costs must have shapes [K,4] and [K]")
    if not len(keys):
        return geometry, counts
    if (np.any(geometry < 0) or np.any(geometry > length) or np.any(counts < 1)
            or np.any(counts > block_size)):
        raise ValueError("arms or costs lie outside valid block geometry")

    # Validate the supplied cached bounds without constructing another [K,4]
    # geometry array. In particular, a shortened or shifted block must not
    # silently alter the canonical candidate set.
    axes, blocks = keys[:, 0], keys[:, 1]
    outer_left = (axes - 1) // 2 - blocks * block_size
    expected_costs = np.minimum(block_size, outer_left - np.maximum(0, axes - length + 1) + 1)
    if (np.any(counts != expected_costs) or np.any(geometry[:, 1] - 1 != outer_left)
            or np.any(geometry[:, 2] != axes - outer_left)
            or np.any(geometry[:, 0] != geometry[:, 1] - counts)
            or np.any(geometry[:, 3] != geometry[:, 2] + counts)):
        raise ValueError("supplied arms/costs do not match the block keys")
    return geometry, counts


def _stats(mode: str, n_blocks: int, lengths: np.ndarray, widths: np.ndarray,
           bucket_sizes: list[int]) -> dict[str, Any]:
    valid_positions = int(lengths.sum())
    padded_positions = int(widths.sum())
    return {
        "fine_layout": mode,
        "fine_segments": len(lengths),
        "fine_bucket_count": len(bucket_sizes),
        "fine_bucket_sizes": bucket_sizes,
        "fine_valid_positions": valid_positions,
        "fine_padded_positions": padded_positions,
        "fine_padding_positions": padded_positions - valid_positions,
        "fine_padding_ratio": padded_positions / valid_positions if valid_positions else 0.0,
        "fine_max_segment_length": int(lengths.max(initial=0)),
        "fine_merged_boundaries": n_blocks - len(lengths),
    }


def pack_fine_layout(keys, length: int, block_size: int, device, *, arms, costs) -> FineLayout:
    """Pack selected keys without adding, deleting or reordering candidates.

    The returned canonical grid keeps *input* key order and increasing t
    within each block, including its original B-wide padding. Merged runs
    join equal axes with block numbers b,b+1 in canonical order.
    Cached arms/costs must be CPU arrays in the same input order; both must
    be supplied, and they are checked against the keys without rebuilding
    full block geometry. Invalid or duplicate keys are rejected.

    """
    length, block_size = _index(length, "length"), _index(block_size, "block_size")
    if length < 0 or block_size < 1:
        raise ValueError("length must be non-negative and block_size must be positive")
    if length > np.iinfo(np.int64).max // 2 or block_size > np.iinfo(np.int64).max:
        raise ValueError("length/block_size exceed supported int64 geometry")
    array = _validated_keys(keys, length, block_size)
    geometry, counts = _geometry(array, length, block_size, arms, costs)
    n_blocks = len(array)
    offsets = np.arange(block_size, dtype=np.int64)[None, :]
    canonical_valid = offsets < counts[:, None]
    canonical_pairs = np.empty((n_blocks, block_size, 2), dtype=np.int64)
    canonical_pairs[:, :, 0] = geometry[:, 1, None] - 1 - offsets
    canonical_pairs[:, :, 1] = geometry[:, 2, None] + offsets
    canonical_pairs[~canonical_valid] = 0
    pair_grid = torch.as_tensor(canonical_pairs, dtype=torch.long, device=device)
    valid = torch.as_tensor(canonical_valid, dtype=torch.bool, device=device)
    _mark_canonical(pair_grid, valid, canonical_pairs, canonical_valid, length)
    mode = "merged_runs"
    if not n_blocks:
        empty = np.empty(0, dtype=np.int64)
        return FineLayout(pair_grid, valid, [], _stats(mode, 0, empty, empty, []))

    sorted_keys = array
    adjacent = ((sorted_keys[1:, 0] == sorted_keys[:-1, 0]) & (sorted_keys[1:, 1] == sorted_keys[:-1, 1] + 1))
    starts = np.flatnonzero(np.r_[True, ~adjacent])
    lengths = np.add.reduceat(counts, starts)
    groups, widths = _group_runs(lengths)
    bucket_sizes = [width for width, _ in groups]
    stats = _stats(mode, n_blocks, lengths, widths, bucket_sizes)
    if stats["fine_padded_positions"] >= 2 * stats["fine_valid_positions"]:
        raise RuntimeError("merged fine layout exceeded its strict 2M padding bound")

    # Flatten selected blocks in their internal sorted order, dropping only
    # original padding. This array contains each valid canonical index once.
    sorted_indices = np.flatnonzero(canonical_valid)
    run_offsets = np.r_[0, np.cumsum(lengths)]
    flat_pairs = canonical_pairs.reshape(-1, 2)
    buckets = []
    for width, runs in groups:
        bucket_offsets = np.arange(width, dtype=np.int64)[None, :]
        bucket_valid = bucket_offsets < lengths[runs, None]
        gather_positions = run_offsets[runs, None] + bucket_offsets
        canonical_indices = np.zeros(bucket_valid.shape, dtype=np.int64)
        canonical_indices[bucket_valid] = sorted_indices[gather_positions[bucket_valid]]
        bucket_pairs = flat_pairs[canonical_indices]
        bucket_pairs[~bucket_valid] = 0
        bucket = FineBucket(
            torch.as_tensor(bucket_pairs, dtype=torch.long, device=device),
            torch.as_tensor(bucket_valid, dtype=torch.bool, device=device),
            torch.as_tensor(np.flatnonzero(bucket_valid), dtype=torch.long, device=device),
            torch.as_tensor(canonical_indices[bucket_valid], dtype=torch.long, device=device),
        )
        _mark_bucket(bucket, length)
        buckets.append(bucket)
    return FineLayout(pair_grid, valid, buckets, stats)


def _mark_canonical(pairs, valid, cpu_pairs, cpu_valid, length):
    if not torch.is_grad_enabled():
        return
    try:
        versions = (pairs._version, valid._version)
    except RuntimeError:
        return
    indices = torch.as_tensor(np.flatnonzero(cpu_valid.reshape(-1)), dtype=torch.long, device=pairs.device)
    selected = pairs.reshape(-1, 2).index_select(0, indices)
    pairs._loss_candidates = (valid, versions, length, indices, selected)


def _mark_bucket(bucket, length):
    # CPU geometry has just passed _validated_keys/_geometry. Retain its exact
    # row-major indices; never send masks to CUDA only to recover these indices.
    try:
        bucket.pairs._verified_cpu_geometry = (length, id(bucket.valid), bucket.pairs._version,
                                               bucket.valid._version)
    except RuntimeError:
        # Inference-mode tensors do not expose a version counter. They retain
        # the original validation path instead of being marked trusted.
        pass


def score_fine_layout(model, encoded, layout):
    if not layout.buckets:
        logits = model.fine_raw(encoded, layout.pair_grid, layout.valid)
    else:
        values, indices = [], []
        for bucket in layout.buckets:
            raw = model.fine_raw(encoded, bucket.pairs, bucket.valid)
            values.append(raw.reshape(-1).index_select(0, bucket.flat_valid_indices))
            indices.append(bucket.flat_canonical_indices)
        flat = torch.cat(values)
        logits = flat.new_full((layout.valid.numel(), ), -1e4).index_copy(0, torch.cat(indices),
                                                                          flat).reshape(layout.valid.shape)
    return {"logits": logits}
