"""Lossless 0-based anti-diagonal geometry and sparse structural decoding.

Only the upper triangle ``0 <= p < q < L`` is represented.  An axis is
``s = p + q``; its near-diagonal left coordinate is ``a_s = (s - 1) // 2``.
The inward-to-outward coordinate ``t = a_s - p`` advances by one along an
axis, including both integer and half-integer geometric centres without
fractional array indices.  No nucleotide or minimum-loop-length mask is used.
"""
from __future__ import annotations

import operator

import numpy as np


def _integer(value, name: str) -> int:
    try:
        return operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _as_pairs(pairs, length: int | None = None) -> np.ndarray:
    """Validate, canonicalise endpoint order, but do not deduplicate."""
    arr = np.asarray(pairs)
    if arr.size == 0:
        return np.empty((0, 2), dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("pairs must have shape [N, 2]")
    if arr.dtype.kind not in "iu":
        if arr.dtype.kind != "f" or not np.isfinite(arr).all() or not np.equal(arr, np.floor(arr)).all():
            raise ValueError("pair coordinates must be integers")
    arr = arr.astype(np.int64, copy=True)
    arr.sort(axis=1)
    if (arr < 0).any() or (arr[:, 0] == arr[:, 1]).any():
        raise ValueError("pairs require distinct non-negative endpoints")
    if length is not None and (arr >= length).any():
        raise ValueError("pair endpoint is outside the sequence")
    return arr


def _block_geometry(keys, L: int, B: int):
    """Return arm bounds, valid costs and maximum span for the supplied keys."""
    L, B = _integer(L, "L"), _integer(B, "B")
    if L < 0 or B < 1:
        raise ValueError("L must be non-negative and B must be positive")
    arr = np.asarray(keys)
    if arr.size == 0:
        empty = np.empty(0, dtype=np.int64)
        return np.empty((0, 4), dtype=np.int64), empty, empty.copy()
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("block keys must have shape [N,2]")
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError("block keys must be finite")
    arr = arr.astype(np.int64, copy=False)
    s, b = arr[:, 0], arr[:, 1]
    valid_axis = (s >= 1) & (s <= 2 * L - 3)
    # Sanitize invalid coordinates before arithmetic, including huge invalid
    # block numbers, so integer overflow cannot turn an empty block into one.
    safe_s = np.where(valid_axis, s, 1)
    a = (safe_s - 1) // 2
    pmin = np.maximum(0, safe_s - (L - 1))
    axis_length = np.where(valid_axis, a - pmin + 1, 0)
    valid = valid_axis & (b >= 0) & (b <= (axis_length - 1) // B)
    offset = np.where(valid, b, 0) * B
    cost = np.where(valid, np.minimum(B, axis_length - offset), 0)
    p_hi = a - offset
    p_lo = p_hi - cost + 1
    arms = np.column_stack((p_lo, p_hi + 1, safe_s - p_hi, safe_s - p_lo + 1))
    arms[~valid] = 0
    return (arms.astype(np.int64, copy=False), cost.astype(np.int64,
                                                           copy=False), np.where(valid, safe_s - 2 * p_lo, 0))


DECODE_THRESHOLD = 0.0


def greedy_matching(pairs, scores, L: int) -> list[tuple[int, int]]:
    """Greedily accept descending-score edges while enforcing one partner/nt.

    Duplicate orientations use their maximum score.  Scores must be finite;
    only scores strictly above zero are accepted. Ties use (left,right) order.
    Crossings are allowed: this is not a pseudoknot-free dynamic program and
    does not claim optimal maximum-weight matching.
    """
    L = _integer(L, "L")
    if L < 0:
        raise ValueError("L must be non-negative")
    arr = _as_pairs(pairs, L)
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or len(values) != len(arr) or not np.isfinite(values).all():
        raise ValueError("scores must be a finite vector matching pairs")
    if len(arr) == 0:
        return []
    order = np.lexsort((arr[:, 1], arr[:, 0]))
    arr, values = arr[order], values[order]
    first = np.r_[True, np.any(arr[1:] != arr[:-1], axis=1)]
    starts = np.flatnonzero(first)
    values = np.maximum.reduceat(values, starts)
    arr = arr[starts]
    rank = np.lexsort((arr[:, 1], arr[:, 0], -values))
    used = np.zeros(L, dtype=np.bool_)
    accepted: list[tuple[int, int]] = []
    for idx in rank:
        if values[idx] <= DECODE_THRESHOLD:
            break
        p, q = map(int, arr[idx])
        if not used[p] and not used[q]:
            used[p] = used[q] = True
            accepted.append((p, q))
    return sorted(accepted)
