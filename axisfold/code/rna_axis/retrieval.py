"""Bounded single-region retrieval; no dense QK similarity matrix.

The only input is one [L,D] descriptor pair for W5(i,j), the legal same-axis
positions (i+r,j-r), r=0..4. Queries are left-arm descriptors and keys are
oppositely oriented right-arm descriptors; only j>i is queried. A returned
anchor identifies a region, not a predicted base pair or a block probability.

For each table, probe and anchor-span band, sorted (hash,sequence-position)
postings are range-searched, then at most C postings are sampled *before*
scoring. Fixed dimensions, tables, probes, bands, caps and near window give
O(L log L) time and O(L) machine words, including index/output sorting. These
are work bounds, not a guarantee that every positive region is retrieved.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time

import numpy as np


@dataclass
class RetrievalResult:
    """Unique upper-triangle region anchors, compatibility scores and costs."""
    anchors: np.ndarray
    scores: np.ndarray
    stats: dict


_KEY_DTYPE = np.dtype([("hash", np.uint64), ("position", np.int64)])


@dataclass
class _PostingIndex:
    keys: np.ndarray
    positions: np.ndarray
    position_bits: int | None


def _packed_position_bits(length: int, hash_bits: int) -> int | None:
    """Bits for 0..L, including the range-search sentinel at position L.

    Packing preserves lexicographic (hash,position) order exactly when the
    full key fits uint64. Otherwise retain the structured-key implementation.
    """
    bits = max(1, int(length).bit_length())
    return bits if bits + hash_bits <= 64 else None


def _mix_u64(values: np.ndarray) -> np.ndarray:
    """Vectorised deterministic integer mixing, with intentional uint64 wrap."""
    z = values.astype(np.uint64, copy=True)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def _pack_signs(projection: np.ndarray) -> np.ndarray:
    out = np.zeros(len(projection), dtype=np.uint64)
    for bit in range(projection.shape[1]):
        out |= (projection[:, bit] >= 0).astype(np.uint64) << np.uint64(bit)
    return out


def _deduplicate(anchors: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if len(anchors) == 0:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    order = np.lexsort((anchors[:, 1], anchors[:, 0]))
    anchors, scores = anchors[order], scores[order]
    starts = np.flatnonzero(np.r_[True, np.any(anchors[1:] != anchors[:-1], axis=1)])
    return anchors[starts], np.maximum.reduceat(scores, starts).astype(np.float32, copy=False)


class BoundedRetriever:
    """Repeatable capped sign-hash region retrieval plus a local branch.

    Config keys are tables, probes (including the unmodified code),
    target_bucket_size, postings_per_query, keep_per_band, near_window, bands,
    and seed. q and k must both have
    shape [L,D]. ``bands`` are inclusive upper bounds on the *anchor* span
    j-i, not on a reference or predicted pair inside W5. Bounds <= W are
    discarded; the first hashed span is W+1, so changing W cannot create a gap.

    A range containing n>C postings is partitioned into C equal-size bins,
    with one deterministic pseudorandom position read from each bin. Only
    visited descriptors receive similarity scores. Each query retains up to
    keep_per_band distinct anchors per band. No near-evidence gate, canonical
    base mask, full-bucket scoring or full-sequence QK matrix is used.
    """

    def __init__(self, cfg: dict, far_threshold: int):
        self.tables = int(cfg["tables"])
        self.probes = int(cfg["probes"])
        self.target_bucket_size = int(cfg["target_bucket_size"])
        self.cap = int(cfg["postings_per_query"])
        self.keep = int(cfg["keep_per_band"])
        self.near_window = int(cfg["near_window"])
        self.seed = int(cfg["seed"])
        self.far_threshold = int(far_threshold)
        self.bands = list(cfg["bands"])
        if min(self.tables, self.probes, self.target_bucket_size, self.cap, self.keep) <= 0:
            raise ValueError("tables, probes, bucket target, posting cap and keep count must be positive")
        if self.near_window < 0 or self.seed < 0:
            raise ValueError("near_window and seed cannot be negative")
        if any(x is not None and (int(x) != x or int(x) < 1) for x in self.bands):
            raise ValueError("span-band endpoints must be positive integers or None")
        self._plane_cache: dict[tuple[int, int], np.ndarray] = {}

    def _ranges(self, L: int) -> list[tuple[int, int]]:
        lo = self.near_window + 1
        ranges: list[tuple[int, int]] = []
        endpoints = sorted({int(x) for x in self.bands if x is not None and int(x) > self.near_window})
        # Always include the open terminal band, including custom ablations.
        for hi in endpoints + [L - 1]:
            hi = min(hi, L - 1)
            if lo <= hi:
                ranges.append((lo, hi))
                lo = hi + 1
        return ranges

    def _planes(self, table: int, dim: int) -> np.ndarray:
        key = (table, dim)
        if key not in self._plane_cache:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, table, dim]))
            planes = rng.standard_normal((dim, 32)).astype(np.float32)
            planes /= np.maximum(np.linalg.norm(planes, axis=0, keepdims=True), 1e-12)
            self._plane_cache[key] = planes
        return self._plane_cache[key]

    def _index(self, q: np.ndarray, k: np.ndarray, table: int, bits: int, probes: int):
        L, dim = q.shape
        planes = self._planes(table, dim)[:, :bits]
        qcodes = np.empty((L, probes), dtype=np.uint64)
        kcodes = np.empty(L, dtype=np.uint64)
        # Fixed chunks avoid a retained full L x log(L) floating projection.
        for start in range(0, L, 2048):
            stop = min(start + 2048, L)
            projection = q[start:stop] @ planes
            base = _pack_signs(projection)
            qcodes[start:stop, 0] = base
            margins = np.abs(projection)
            for probe in range(1, probes):
                # Fixed repeated argmin is O(probes*bits), without sorting bits.
                flip = np.argmin(margins, axis=1)
                qcodes[start:stop, probe] = base ^ (np.uint64(1) << flip.astype(np.uint64))
                margins[np.arange(stop - start), flip] = np.inf
            kcodes[start:stop] = _pack_signs(k[start:stop] @ planes)
        positions = np.arange(L, dtype=np.int64)
        order = np.lexsort((positions, kcodes))
        sorted_codes, sorted_positions = kcodes[order], positions[order]
        position_bits = _packed_position_bits(L, bits)
        if position_bits is not None:
            keys = (sorted_codes << np.uint64(position_bits)) | sorted_positions.astype(np.uint64)
        else:
            keys = np.empty(L, dtype=_KEY_DTYPE)
            keys["hash"], keys["position"] = sorted_codes, sorted_positions
        index = _PostingIndex(keys, sorted_positions, position_bits)
        boundaries = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]]) if L else np.empty(
            0, dtype=np.int64)
        sizes = np.diff(np.r_[boundaries, L])
        return index, qcodes, sizes

    def retrieve(self, q, k) -> RetrievalResult:
        started = time.perf_counter()
        q = np.asarray(q, dtype=np.float32)
        k = np.asarray(k, dtype=np.float32)
        if q.ndim != 2 or k.ndim != 2 or q.shape != k.shape or q.shape[1] < 1:
            raise ValueError(
                "q and k must have identical [L,D] single-region descriptor shapes; 3-D inputs are not supported"
            )
        if not np.isfinite(q).all() or not np.isfinite(k).all():
            raise ValueError("retrieval descriptors must be finite")
        L, _ = q.shape
        q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
        k = k / np.maximum(np.linalg.norm(k, axis=-1, keepdims=True), 1e-12)
        bits = min(32, max(3, math.ceil(math.log2(max(1.0, L / self.target_bucket_size)))))
        probes = min(self.probes, bits + 1)
        ranges = self._ranges(L)
        posting_bound = L * self.tables * probes * len(ranges) * self.cap
        stats = {
            "length": L,
            "hash_bits": bits,
            "probes": probes,
            "tables": self.tables,
            "near_window": self.near_window,
            "retrieval_unit": "same_axis_region",
            "span_basis": "anchor_j_minus_i",
            "span_ranges": [[lo, hi] for lo, hi in ranges],
            "posting_visits": 0,
            "posting_accesses": 0,
            "coarse_score_count": 0,
            "range_queries": 0,
            "nonempty_range_queries": 0,
            "capped_ranges": 0,
            "max_range_size": 0,
            "bucket_count": 0,
            "bucket_entries": 0,
            "max_bucket_size": 0,
            "oversized_bucket_count": 0,
            "theoretical_posting_bound": posting_bound,
            "sampling_policy": "deterministic_stratified_before_similarity",
            "hash_seconds": 0.0,
            "near_seconds": 0.0,
        }
        anchor_chunks: list[np.ndarray] = []
        score_chunks: list[np.ndarray] = []
        near_count = 0
        near_started = time.perf_counter()
        for distance in range(1, min(self.near_window, L - 1) + 1):
            left = np.arange(L - distance, dtype=np.int64)
            scores = np.einsum("id,id->i", q[:-distance], k[distance:], optimize=False)
            anchor_chunks.append(np.column_stack((left, left + distance)))
            score_chunks.append(scores.astype(np.float32, copy=False))
            near_count += len(left)
        stats["near_seconds"] = time.perf_counter() - near_started
        stats["coarse_score_count"] = near_count
        stats["theoretical_coarse_bound"] = near_count + posting_bound
        stats["theoretical_region_anchor_bound"] = min(L * (L - 1) // 2,
                                                       near_count + L * len(ranges) * self.keep)
        global_started = time.perf_counter()
        if ranges:
            query_rows = np.arange(L, dtype=np.int64)
            hash_started = time.perf_counter()
            indices = []
            for table in range(self.tables):
                index, qcodes, sizes = self._index(q, k, table, bits, probes)
                indices.append((index, qcodes))
                stats["bucket_count"] += len(sizes)
                stats["bucket_entries"] += int(sizes.sum())
                stats["max_bucket_size"] = max(stats["max_bucket_size"], int(sizes.max(initial=0)))
                stats["oversized_bucket_count"] += int(np.count_nonzero(sizes > self.cap))
            stats["hash_seconds"] = time.perf_counter() - hash_started
            table_results = _tables(self, q, k, indices, probes, ranges)
            for band, (lo, hi) in enumerate(ranges):
                candidates = np.concatenate([result[band][0] for result in table_results], axis=1)
                similarities = np.concatenate([result[band][1] for result in table_results], axis=1)
                for result in table_results:
                    visits, queries, nonempty, capped, maximum = result[band][2]
                    stats['posting_visits'] += visits
                    stats['coarse_score_count'] += visits
                    stats['range_queries'] += queries
                    stats['nonempty_range_queries'] += nonempty
                    stats['capped_ranges'] += capped
                    stats['max_range_size'] = max(stats['max_range_size'], maximum)
                # Rank only visited keys, retaining distinct anchors per band.
                for _ in range(self.keep):
                    best = np.argmax(similarities, axis=1)
                    scores = similarities[query_rows, best]
                    valid = np.isfinite(scores)
                    if not valid.any():
                        break
                    partners = candidates[query_rows, best]
                    anchor_chunks.append(np.column_stack((query_rows[valid], partners[valid])))
                    score_chunks.append(scores[valid].astype(np.float32, copy=False))
                    similarities[candidates == partners[:, None]] = -np.inf
        stats["global_seconds"] = time.perf_counter() - global_started
        if anchor_chunks:
            anchors, scores = assemble(np.concatenate(anchor_chunks), np.concatenate(score_chunks), L,
                                       self.near_window)
        else:
            anchors, scores = np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
        distances = anchors[:, 1] - anchors[:, 0]
        stats["posting_accesses"] = stats["posting_visits"]
        stats["unique_region_anchors"] = len(anchors)
        stats["near_region_count"] = int(np.count_nonzero(distances <= self.near_window))
        stats["nonlocal_region_count"] = int(np.count_nonzero(distances > self.near_window))
        stats["far_region_count"] = int(np.count_nonzero(distances > self.far_threshold))
        stats["retrieval_seconds"] = time.perf_counter() - started
        if stats["posting_visits"] > posting_bound:
            raise RuntimeError("Internal error: posting visit budget exceeded")
        return RetrievalResult(anchors.astype(np.int64, copy=False), scores, stats)


def cached_sample(self, index, codes, lo: int, hi: int, salt: int, cache):
    """Return capped posting values; structured search enforces hash+range."""
    L = len(codes)
    queries = np.arange(L, dtype=np.int64)
    lower = np.minimum(queries + lo, L)
    upper = np.minimum(queries + hi, L - 1)
    if index.position_bits is not None:
        prefix = codes << np.uint64(index.position_bits)
        left = prefix | lower.astype(np.uint64)
        right = prefix | upper.astype(np.uint64)
    else:
        left = np.empty(L, dtype=_KEY_DTYPE)
        right = np.empty(L, dtype=_KEY_DTYPE)
        left["hash"] = right["hash"] = codes
        left["position"], right["position"] = lower, upper
    key = (id(index), codes.ctypes.data, codes.strides, len(codes))
    previous = cache.get(key)
    starts = previous[1] if previous is not None and previous[0] + 1 == lo else np.searchsorted(
        index.keys, left, side="left")
    ends = np.searchsorted(index.keys, right, side="right")
    cache[key] = (hi, ends)
    counts = np.maximum(ends - starts, 0)
    sampled = np.full((L, self.cap), -1, dtype=np.int64)
    # Only these bounded gathers read candidate posting positions. Binary
    # search metadata comparisons belong to the O(log L) lookup cost.
    rows, slots = np.nonzero(counts[:, None] > np.arange(self.cap)[None, :])
    if len(rows):
        n = counts[rows]
        bin_lo = (slots * n) // self.cap
        bin_hi = ((slots + 1) * n) // self.cap
        widths = np.maximum(bin_hi - bin_lo, 1).astype(np.uint64)
        rnd = _mix_u64(
            rows.astype(np.uint64) + np.uint64(salt) +
            (slots.astype(np.uint64) + np.uint64(1)) * np.uint64(104729))
        offsets = np.where(n <= self.cap, slots, bin_lo + (rnd % widths).astype(np.int64))
        sampled[rows, slots] = index.positions[starts[rows] + offsets]
    return sampled, counts


def packed_deduplicate(anchors, scores):
    if len(anchors) == 0: return _deduplicate(anchors, scores)
    if anchors.dtype != np.int64 or anchors.ndim != 2 or anchors.shape[1] != 2 or np.any(anchors < 0):
        return _deduplicate(anchors, scores)
    bits = max(1, int(anchors[:, 1].max()).bit_length())
    if bits + int(anchors[:, 0].max()).bit_length() > 63: return _deduplicate(anchors, scores)
    keys = (anchors[:, 0] << bits) | anchors[:, 1]
    order = np.argsort(keys, kind='stable')
    keys = keys[order]
    starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
    return anchors[order[starts]], np.maximum.reduceat(scores[order], starts).astype(np.float32, copy=False)


def assemble(anchors, scores, length, window):
    """Near diagonals are complete/disjoint; sort only sparse global anchors."""
    near = anchors[:, 1] - anchors[:, 0] <= window
    near_counts = np.minimum(window, np.maximum(length - 1 - np.arange(length), 0))
    if int(near_counts.sum()) != int(near.sum()):
        return packed_deduplicate(anchors, scores)
    far, far_scores = packed_deduplicate(anchors[~near], scores[~near])
    far_counts = np.bincount(far[:, 0], minlength=length)
    counts = near_counts + far_counts
    starts = counts.cumsum() - counts
    out = np.empty((int(counts.sum()), 2), dtype=np.int64)
    out_scores = np.empty(len(out), dtype=np.float32)
    local = anchors[near]
    destinations = starts[local[:, 0]] + local[:, 1] - local[:, 0] - 1
    out[destinations], out_scores[destinations] = local, scores[near]
    far_starts = far_counts.cumsum() - far_counts
    destinations = starts[far[:, 0]] + near_counts[far[:, 0]] + np.arange(len(far)) - far_starts[far[:, 0]]
    out[destinations], out_scores[destinations] = far, far_scores
    return out, out_scores


from concurrent.futures import ThreadPoolExecutor
import atexit
import threading

_executors = {}
_lock = threading.Lock()


def _executor(workers):
    with _lock:
        if workers not in _executors:
            _executors[workers] = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='rna_lsh')
        return _executors[workers]


def shutdown():
    with _lock:
        pools = list(_executors.values())
        _executors.clear()
    for pool in pools:
        pool.shutdown(wait=True, cancel_futures=True)


atexit.register(shutdown)


def _table(self, q, k, index, qcodes, table, probes, ranges):
    length = len(q)
    results = []
    cache = {}
    for band, (lo, hi) in enumerate(ranges):
        candidates = np.full((length, probes * self.cap), -1, dtype=np.int64)
        similarities = np.full(candidates.shape, -np.inf, dtype=np.float32)
        visits = nonempty = capped = maximum = 0
        for probe in range(probes):
            salt = (self.seed + 10007 * (table + 1) + 1009 * (probe + 1) + 97 * (band + 1)) % (2**64)
            values, counts = cached_sample(self, index, qcodes[:, probe], lo, hi, salt, cache)
            cursor = probe * self.cap
            candidates[:, cursor:cursor + self.cap] = values
            rows, slots = np.nonzero(values >= 0)
            if len(rows):
                similarities[rows, cursor + slots] = np.einsum('nd,nd->n',
                                                               q[rows],
                                                               k[values[rows, slots]],
                                                               optimize=False)
            visits += len(rows)
            nonempty += int(np.count_nonzero(counts))
            capped += int(np.count_nonzero(counts > self.cap))
            maximum = max(maximum, int(counts.max(initial=0)))
        results.append((candidates, similarities, (visits, length * probes, nonempty, capped, maximum)))
    return results


def _tables(self, q, k, indices, probes, ranges):
    workers = 1 if len(q) < 1024 else (4 if len(q) >= 2048 else 2)
    if workers == 1:
        return [
            _table(self, q, k, index, qcodes, table, probes, ranges)
            for table, (index, qcodes) in enumerate(indices)
        ]
    pool = _executor(workers)
    futures = [
        pool.submit(_table, self, q, k, index, qcodes, table, probes, ranges)
        for table, (index, qcodes) in enumerate(indices)
    ]
    try:
        # Completion order cannot change table/probe column order or ties.
        return [future.result() for future in futures]
    finally:
        for future in futures:
            future.cancel()
