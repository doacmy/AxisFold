"""Map retrieved regions to blocks and select by evidence under the valid-pair budget."""
from dataclasses import dataclass
import math
import numpy as np
from .geometry import _as_pairs, _block_geometry


@dataclass
class BlockPool:
    keys: list
    scores: np.ndarray
    arms: np.ndarray
    costs: np.ndarray
    stats: dict


def _entries(anchors, scores, L: int):
    raw = np.asarray(anchors)
    # The retriever already returns validated, sorted, unique int64 anchors.
    # Verify that contract in O(N), avoiding another copy and two sorts. All
    # other public inputs retain the original validation/deduplication path.
    if (raw.dtype == np.int64 and raw.ndim == 2 and raw.shape[1] == 2
            and np.all((raw[:, 0] >= 0) & (raw[:, 0] < raw[:, 1]) & (raw[:, 1] < L))):
        arr = raw
    else:
        arr = _as_pairs(anchors, L)
        if len(arr) and np.any(raw[:, 0] >= raw[:, 1]):
            raise ValueError("region anchors must satisfy i<j; reverse-arm scores are not interchangeable")
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or len(scores) != len(arr) or not np.isfinite(scores).all():
        raise ValueError("region scores must be finite and match anchors")
    if not len(arr):
        return arr, scores
    if len(arr) == 1 or np.all((arr[1:, 0] > arr[:-1, 0])
                               | ((arr[1:, 0] == arr[:-1, 0]) & (arr[1:, 1] > arr[:-1, 1]))):
        return arr, scores
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    arr, scores = arr[order], scores[order]
    starts = np.flatnonzero(np.r_[True, np.any(arr[1:] != arr[:-1], axis=1)])
    return arr[starts], np.maximum.reduceat(scores, starts)


def _log1p_exact(values: np.ndarray) -> np.ndarray:
    """Reuse scalar math.log1p results, preserving the v3 feature rounding."""
    unique, inverse = np.unique(values, return_inverse=True)
    logs = np.fromiter((math.log1p(int(value)) for value in unique), dtype=np.float64, count=len(unique))
    return logs[inverse]


def packed_order(axes, blocks):
    bits = max(1, int(blocks.max(initial=0)).bit_length())
    if bits + int(axes.max(initial=0)).bit_length() > 63:
        return np.lexsort((blocks, axes))
    return np.argsort((axes << bits) | blocks, kind='stable')


def _group_sorted(axes, blocks, scores):
    if not len(axes):
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=scores.dtype)
    order = packed_order(axes, blocks)
    a, b, s = axes[order], blocks[order], scores[order]
    starts = np.flatnonzero(np.r_[True, (a[1:] != a[:-1]) | (b[1:] != b[:-1])])
    return np.column_stack((a[starts], b[starts])), np.diff(np.r_[starts,
                                                                  len(a)]), np.maximum.reduceat(s, starts)


def group_support(axes, blocks, scores, length):
    small = blocks < 2
    # Two central blocks per axis require only O(L) bins. For sparse public
    # inputs use the sort path rather than allocating by a huge sequence length.
    if int(small.sum()) < 2 * length:
        return _group_sorted(axes, blocks, scores)
    codes = 2 * axes[small] + blocks[small]
    counts = np.bincount(codes, minlength=4 * length)
    maxima = np.full(len(counts), -np.inf, dtype=scores.dtype)
    np.maximum.at(maxima, codes, scores[small])
    occupied = np.flatnonzero(counts)
    # numpy's indexed max and segmented max can choose different signs for
    # equal +0/-0 values. Preserve even those bits via the established path.
    if np.any(maxima[occupied] == 0):
        return _group_sorted(axes, blocks, scores)
    near_keys = np.column_stack((occupied // 2, occupied % 2))
    far_keys, far_counts, far_maxima = _group_sorted(axes[~small], blocks[~small], scores[~small])
    keys = np.concatenate((near_keys, far_keys))
    totals = np.concatenate((counts[occupied], far_counts))
    values = np.concatenate((maxima[occupied], far_maxima))
    order = packed_order(keys[:, 0], keys[:, 1])
    return keys[order], totals[order], values[order]


def build_block_pool(entry_anchors, entry_scores, L, cfg):
    if int(L) != L or L < 0:
        raise ValueError("L must be a non-negative integer")
    L = int(L)
    anchors, values = _entries(entry_anchors, entry_scores, L)
    B, width = cfg["block_size"], cfg["region_width"]
    intersections = (width - 1 + B - 1) // B + 1
    if len(anchors):
        axes = anchors.sum(axis=1)
        t = (axes - 1) // 2 - anchors[:, 0]
        lo, hi = np.maximum(0, t - width + 1) // B, t // B
        all_axes, all_blocks, all_scores = [], [], []
        for offset in range(intersections):
            blocks = lo + offset
            valid = blocks <= hi
            all_axes.append(axes[valid])
            all_blocks.append(blocks[valid])
            all_scores.append(values[valid])
        axes, blocks, scores = np.concatenate(all_axes), np.concatenate(all_blocks), np.concatenate(
            all_scores)
        keys, counts, maxima = group_support(axes, blocks, scores, L)
    else:
        keys = np.empty((0, 2), dtype=np.int64)
        counts = np.empty(0, dtype=np.int64)
        maxima = np.empty(0, dtype=np.float64)
    proposed = len(keys)
    logs = _log1p_exact(counts)
    arms, costs, dmax = _block_geometry(keys, L, B)
    far = dmax > cfg["far_threshold"]
    # Match the original float32 evidence columns before combining in float64.
    scores = maxima.astype(np.float32).astype(np.float64) + 0.05 * logs.astype(np.float32).astype(np.float64)
    stats = {
        "entry_regions": len(anchors),
        "proposed_blocks_before_cap": proposed,
        "max_blocks_per_region": intersections,
        "oracle_injection": False,
        "pool_blocks": len(keys),
        "pool_axes": len(np.unique(keys[:, 0])),
        "pool_candidate_pairs": int(costs.sum()),
        "pool_far_blocks": int(far.sum()),
        "block_size": B,
        "region_width": width,
        "far_threshold": int(cfg["far_threshold"]),
        "features_use_labels": False,
        "proposal_mapping": "exact_region_intersections"
    }
    return BlockPool(list(zip(keys[:, 0].tolist(), keys[:, 1].tolist())), scores, arms, costs, stats)


def select_blocks(pool, L, budget_per_nt):
    if int(L) != L or L < 0 or not math.isfinite(float(budget_per_nt)) or budget_per_nt < 0:
        raise ValueError('L and budget_per_nt must be finite and non-negative')
    values = np.asarray(pool.scores, dtype=np.float64)
    costs = np.asarray(pool.costs, dtype=np.int64)
    if values.ndim != 1 or len(values) != len(pool.keys) or not np.isfinite(values).all():
        raise ValueError('Invalid utility')
    if len(costs) != len(values) or (costs <= 0).any(): raise ValueError('Invalid costs')
    budget = min(math.floor(budget_per_nt * L), L * (L - 1) // 2)
    if budget <= 0 or not len(values): return np.empty(0, dtype=np.int64)
    rank = np.argsort(-values, kind='stable')
    ordered = costs[rank]
    selected = np.zeros(len(values), dtype=np.bool_)
    cursor = 0
    remaining = budget
    while cursor < len(rank) and remaining:
        cumulative = ordered[cursor:].cumsum(dtype=np.int64)
        count = int(np.searchsorted(cumulative, remaining, side='right'))
        if count:
            selected[rank[cursor:cursor + count]] = True
            remaining -= int(cumulative[count - 1])
            cursor += count
        if not remaining or cursor >= len(rank): break
        # Match the original greedy "skip oversized, continue" rule exactly.
        eligible = np.flatnonzero(ordered[cursor:] <= remaining)
        if not len(eligible): break
        cursor += int(eligible[0])
    return np.flatnonzero(selected).astype(np.int64, copy=False)
