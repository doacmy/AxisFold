"""Regional contrastive retrieval and span-balanced pair BCE for P2E4F0-DF."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from typing import Any, Iterable

import torch
from torch import Tensor
from torch.nn import functional as F

SPAN_BOUNDARIES = (64, 256, 512, 1024, 2048)


@dataclass(frozen=True)
class PairTargets:
    """Static targets prepared from original G, independent of model proposals.

    Construct via :func:`prepare_targets`. Training may cache this object on
    CPU, then move one record to the model device for its current step. Fine
    supervision uses only ``true_pair_keys``; regional positives are separate.
    No model features, sampled negatives, or autograd graph are stored here.
    """

    length: int
    region_width: int
    original_pairs: Tensor
    true_pair_keys: Tensor
    positive_anchors: Tensor
    positive_region_keys: Tensor

    def _copy_to(self, device: torch.device | str) -> PairTargets:
        target = torch.device(device)
        if self.original_pairs.device == target:
            return self
        return PairTargets(
            self.length,
            self.region_width,
            self.original_pairs.to(target),
            self.true_pair_keys.to(target),
            self.positive_anchors.to(target),
            self.positive_region_keys.to(target),
        )

    def to(self, device):
        target = torch.device(device)
        fields = (self.original_pairs, self.true_pair_keys, self.positive_anchors, self.positive_region_keys)
        if target.type != 'cuda' or not all(t.device.type == 'cpu' and t.dtype == torch.long for t in fields):
            return self._copy_to(device)
        packed = torch.cat([t.reshape(-1) for t in fields]).to(target)
        pieces = packed.split([t.numel() for t in fields])
        return PairTargets(self.length, self.region_width,
                           *(part.reshape(t.shape) for part, t in zip(pieces, fields)))


def _pairs_tensor(pairs: Any, device: torch.device, length: int, strict: bool = True) -> Tensor:
    if pairs is None:
        return torch.empty((0, 2), dtype=torch.long, device=device)
    if not isinstance(pairs, (Tensor, list, tuple)) and not hasattr(pairs, "shape"):
        pairs = list(pairs)
    result = torch.as_tensor(pairs, dtype=torch.long, device=device)
    if result.numel() == 0:
        return result.reshape(0, 2)
    if result.shape[-1] != 2:
        raise ValueError("pairs must have a final dimension of two")
    result = result.reshape(-1, 2)
    result = torch.stack(
        (torch.minimum(result[:, 0], result[:, 1]), torch.maximum(result[:, 0], result[:, 1])), dim=-1)
    valid = (result[:, 0] >= 0) & (result[:, 1] < length) & (result[:, 0] < result[:, 1])
    if strict:
        if not bool(valid.all()):
            raise ValueError("truth contains an out-of-range index or a self pair")
        return result
    return result[valid]


def _sorted_truth_keys(truth: Tensor, length: int) -> Tensor:
    return torch.unique(truth[:, 0] * length + truth[:, 1], sorted=True)


def _pairs_from_keys(keys: Tensor, length: int) -> Tensor:
    if keys.numel() == 0:
        return keys.new_empty((0, 2))
    return torch.stack((keys.div(length, rounding_mode="floor"), keys.remainder(length)), dim=-1)


def _contains(sorted_keys: Tensor, values: Tensor) -> Tensor:
    if sorted_keys.numel() == 0:
        return torch.zeros_like(values, dtype=torch.bool)
    where = torch.searchsorted(sorted_keys, values.contiguous())
    return (where < sorted_keys.numel()) & (sorted_keys[where.clamp_max(sorted_keys.numel() - 1)] == values)


def _random(shape: tuple[int, ...], device: torch.device, generator: torch.Generator | None) -> Tensor:
    # A caller may deliberately supply a CPU generator even for a CUDA model.
    sample_device = device if generator is None else torch.device(generator.device)
    return torch.rand(shape, device=sample_device, generator=generator).to(device=device)


def _make_generator(device: torch.device, generator: torch.Generator | None,
                    seed: int | None) -> torch.Generator | None:
    if generator is not None and seed is not None:
        raise ValueError("pass generator or seed, not both")
    if generator is None and seed is not None:
        generator = torch.Generator(device=device)
        generator.manual_seed(int(seed))
    return generator


def _sample_ordered_negatives(left: Tensor, right: Tensor, length: int, count: int,
                              generator: torch.Generator | None) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Uniform samples within i<j, excluding the particular positive partner."""
    shape = (left.numel(), count)
    forward_count = (length - left - 2).clamp_min(0)
    forward_offset = (_random(shape, left.device, generator) * forward_count.clamp_min(1)[:, None]).long()
    forward = left[:, None] + 1 + forward_offset
    forward = forward + (forward >= right[:, None]).long()
    forward = forward.clamp(0, max(length - 1, 0))
    forward_valid = (forward_count[:, None] > 0).expand(shape)

    backward_count = (right - 1).clamp_min(0)
    backward = (_random(shape, left.device, generator) * backward_count.clamp_min(1)[:, None]).long()
    backward = backward + (backward >= left[:, None]).long()
    backward = backward.clamp(0, max(length - 1, 0))
    backward_valid = (backward_count[:, None] > 0).expand(shape)
    return forward, forward_valid, backward, backward_valid


def _sample_hard_by_anchor(
    hard: Tensor,
    anchors: Tensor,
    length: int,
    count: int,
    reverse: bool,
    generator: torch.Generator | None,
    *,
    sorted_by_left: bool = False,
) -> tuple[Tensor, Tensor]:
    """CSR-like grouping: O(E log E + L + P*count), not O(E*P)."""
    if count == 0 or hard.numel() == 0:
        shape = (anchors.numel(), count)
        return torch.zeros(shape, dtype=torch.long, device=anchors.device), torch.zeros(shape,
                                                                                        dtype=torch.bool,
                                                                                        device=anchors.device)
    groups = hard[:, 1] if reverse else hard[:, 0]
    partners = hard[:, 0] if reverse else hard[:, 1]
    if reverse or not sorted_by_left:
        order = torch.argsort(groups * length + partners)
        groups, partners = groups[order], partners[order]
    sizes = torch.bincount(groups, minlength=length)
    starts = sizes.cumsum(0) - sizes
    selected_sizes = sizes[anchors]
    relative = (_random(
        (anchors.numel(), count), anchors.device, generator) * selected_sizes.clamp_min(1)[:, None]).long()
    positions = (starts[anchors, None] + relative).clamp_max(partners.numel() - 1)
    return partners[positions], (selected_sizes[:, None] > 0).expand_as(positions)


def _positive_region_anchors(truth: Tensor, length: int, region_width: int = 5) -> Tensor:
    """Expand normalized original G into unique legal anchors of positive W5.

    A true pair (p,q) belongs to W5(p-r,q+r) for r=0,...,4. Generating these
    entries needs at most 5|G| intermediate anchors; deduplication sorts their
    scalar keys. This helper is not a replacement for pair-level truth G.
    """
    if region_width != 5:
        raise ValueError("Regional retrieval requires region_width=5")
    if truth.numel() == 0:
        return truth.new_empty((0, 2))
    offsets = torch.arange(region_width, device=truth.device, dtype=torch.long)
    left = truth[:, 0, None] - offsets
    right = truth[:, 1, None] + offsets
    valid = (left >= 0) & (right < length) & (left < right)
    keys = torch.unique((left * length + right)[valid], sorted=True)
    return _pairs_from_keys(keys, length)


def prepare_targets(
    true_pairs: Any,
    length: int,
    *,
    region_width: int = 5,
    device: torch.device | str | None = None,
) -> PairTargets:
    """Prepare immutable geometry from original G without consuming any RNG.

    Unique scalar keys i*L+j have exactly the lexicographic order of unique
    integer pair rows. They avoid the expensive generic ``unique(dim=0)`` path.
    Passing an existing matching object reuses it (or only moves its tensors).
    """
    if region_width != 5:
        raise ValueError("Regional retrieval requires region_width=5")
    if isinstance(true_pairs, PairTargets):
        if true_pairs.length != length or true_pairs.region_width != region_width:
            raise ValueError("Prepared targets do not match the sequence length/region width")
        return true_pairs if device is None else true_pairs.to(device)
    if device is None:
        device = true_pairs.device if isinstance(true_pairs, Tensor) else torch.device("cpu")
    truth = _pairs_tensor(true_pairs, torch.device(device), length)
    keys = _sorted_truth_keys(truth, length)
    truth = _pairs_from_keys(keys, length)
    positive = _positive_region_anchors(truth, length, region_width)
    region_keys = positive[:, 0] * length + positive[:, 1]
    return PairTargets(length, region_width, truth, keys, positive, region_keys)


def _checked_anchors(anchors: Any, device: torch.device, length: int) -> Tensor:
    """Filter hard anchors without reversing their oriented arm convention."""
    if anchors is None:
        return torch.empty((0, 2), dtype=torch.long, device=device)
    if not isinstance(anchors, (Tensor, list, tuple)) and not hasattr(anchors, "shape"):
        anchors = list(anchors)
    anchors = torch.as_tensor(anchors, dtype=torch.long, device=device)
    if anchors.numel() == 0:
        return anchors.reshape(0, 2)
    if anchors.shape[-1] != 2:
        raise ValueError("hard_anchors must have a final dimension of two")
    anchors = anchors.reshape(-1, 2)
    valid = (anchors[:, 0] >= 0) & (anchors[:, 0] < anchors[:, 1]) & (anchors[:, 1] < length)
    # Keep exactly the old row-wise unique's lexicographic order. The fixed
    # negative-sampling RNG therefore maps to the same hard partners.
    return _pairs_from_keys(_sorted_truth_keys(anchors[valid], length), length)


def _sample_region_negatives(
    positive_anchors: Tensor,
    length: int,
    count: int,
    generator: torch.Generator | None,
    hard_anchors: Any = None,
    *,
    positive_keys: Tensor | None = None,
) -> dict[str, Tensor]:
    """Fixed-budget samples excluding every positive region in either tower.

    The partner masks, rather than rejection sampling, enforce the exclusion.
    Hard regions replace at most half of uniform slots (one when count=1).
    Counts of excluded entries describe rejected hard anchors and sampled
    slots, not the number of distinct regions in the complete negative space.
    """
    left, right = positive_anchors[:, 0], positive_anchors[:, 1]
    keys = _sorted_truth_keys(positive_anchors, length) if positive_keys is None else positive_keys
    forward, f_valid, backward, b_valid = _sample_ordered_negatives(left, right, length, count, generator)
    hard = _hard_anchors_tensor(hard_anchors, positive_anchors.device, length)
    if hard.numel() and count:
        hard_positive = _contains(keys, hard[:, 0] * length + hard[:, 1])
        hard = hard[~hard_positive]
        hard_slots = max(1, count // 2)
        h_forward, hf_valid = _sample_hard_by_anchor(
            hard,
            left,
            length,
            hard_slots,
            False,
            generator,
            sorted_by_left=True,
        )
        h_backward, hb_valid = _sample_hard_by_anchor(hard, right, length, hard_slots, True, generator)
        forward = torch.cat(
            (torch.where(hf_valid, h_forward, forward[:, :hard_slots]), forward[:, hard_slots:]), dim=1)
        backward = torch.cat(
            (torch.where(hb_valid, h_backward, backward[:, :hard_slots]), backward[:, hard_slots:]), dim=1)
        f_valid = torch.cat((f_valid[:, :hard_slots] | hf_valid, f_valid[:, hard_slots:]), dim=1)
        b_valid = torch.cat((b_valid[:, :hard_slots] | hb_valid, b_valid[:, hard_slots:]), dim=1)
    forward_positive = _contains(keys, left[:, None] * length + forward)
    backward_positive = _contains(keys, backward * length + right[:, None])
    return {
        "forward": forward,
        "forward_valid": f_valid & ~forward_positive,
        "backward": backward,
        "backward_valid": b_valid & ~backward_positive,
    }


def _stratified_mean(losses: Tensor,
                     spans: Tensor,
                     labels: Tensor | None = None,
                     boundaries: Iterable[int] = SPAN_BOUNDARIES) -> Tensor:
    if losses.numel() == 0:
        return losses.sum() * 0
    boundaries = tuple(int(v) for v in boundaries)
    bins = torch.bucketize(spans.contiguous(), torch.tensor(boundaries,
                                                            dtype=spans.dtype,
                                                            device=spans.device))
    n_bins = len(boundaries) + 1
    if labels is None:
        total = losses.new_zeros(n_bins).scatter_add(0, bins, losses)
        counts = losses.new_zeros(n_bins).scatter_add(0, bins, torch.ones_like(losses))
        active = counts > 0
        return (total / counts.clamp_min(1))[active].mean()
    groups = 2 * bins + labels.long()
    total = losses.new_zeros(2 * n_bins).scatter_add(0, groups, losses).reshape(n_bins, 2)
    counts = losses.new_zeros(2 * n_bins).scatter_add(0, groups, torch.ones_like(losses)).reshape(n_bins, 2)
    present = counts > 0
    bin_means = ((total / counts.clamp_min(1)) * present).sum(-1) / present.sum(-1).clamp_min(1)
    return bin_means[present.any(-1)].mean()


def region_retrieval_loss(
    q: Tensor,
    k: Tensor,
    true_pairs: Any,
    region_width: int = 5,
    generator: torch.Generator | None = None,
    seed: int | None = None,
    negatives: int = 16,
    temperature: float = 0.15,
    hard_anchors: Any = None,
) -> dict[str, Tensor]:
    """Sampled dual-tower ranking of width-five regions, from original G.

    Pass original true base pairs (or their prepared PairTargets), never
    preexpanded regional anchors. Target preparation constructs all legal
    A5+ = {(p-r,q+r): (p,q) in G, 0<=r<5}; a cached PairTargets reuses the
    same geometry without rebuilding it on each loss call.
    A positive means ANY pair in its W5 exists; neither continuity nor five
    occupied positions is required. Every member of A5+ is also excluded from
    both uniform and hard negatives, including other positives for the same
    query. No caller-supplied positive region set or legacy pair-loss alias is
    supported. Untyped arrays cannot intrinsically prove their label origin;
    callers must preserve G separately for block and fine-pair supervision.

    A positive region i<j supervises q_i -> k_j and k_j -> q_i, not q_j -> k_i.
    Each direction uses at most ``negatives`` slots per unique positive region.
    Hard negatives replace slots rather than increasing that budget. Scores
    are contrastive ranking scores, not calibrated occupancy probabilities.
    Empty G produces a differentiable zero; no full-sequence softmax exists.
    """
    if q.ndim != 2 or q.shape != k.shape or q.device != k.device or q.dtype != k.dtype:
        raise ValueError("q and k must have identical [L,D] shapes, devices, and dtypes")
    if not q.is_floating_point() or q.shape[1] < 1:
        raise ValueError("q and k must be floating-point descriptors with D >= 1")
    if region_width != 5:
        raise ValueError("Regional retrieval requires region_width=5")
    if negatives < 0 or not 0 < temperature < float("inf"):
        raise ValueError("negatives must be nonnegative and temperature positive")
    length = q.shape[0]
    targets = prepare_targets(true_pairs, length, region_width=region_width, device=q.device)
    truth = targets.original_pairs
    generator = _make_generator(q.device, generator, seed)
    if truth.numel() == 0:
        zero = (q.sum() + k.sum()) * 0
        count = q.new_zeros((), dtype=torch.long)
        return {"loss": zero, "positive_regions": count, "sampled_negatives": count}
    positive_anchors = targets.positive_anchors
    left, right = positive_anchors[:, 0], positive_anchors[:, 1]
    sampled = _sample_region_negatives(
        positive_anchors,
        length,
        negatives,
        generator,
        hard_anchors,
        positive_keys=targets.positive_region_keys,
    )
    forward, backward = sampled["forward"], sampled["backward"]
    f_valid, b_valid = sampled["forward_valid"], sampled["backward_valid"]
    left_q, right_k = q[left], k[right]
    positive = (left_q * right_k).sum(-1) / temperature
    # Batched matrix-vector products avoid materializing the elementwise
    # [positive_regions, negatives, D] product before its feature reduction.
    # Partner indices, masks, random draws, and the contrastive objective stay
    # unchanged; floating-point reduction association may differ slightly.
    forward_scores = torch.bmm(k[forward], left_q.unsqueeze(-1)).squeeze(-1) / temperature
    backward_scores = torch.bmm(q[backward], right_k.unsqueeze(-1)).squeeze(-1) / temperature
    forward_scores = forward_scores.masked_fill(~f_valid, float("-inf"))
    backward_scores = backward_scores.masked_fill(~b_valid, float("-inf"))
    forward_ce = torch.logsumexp(torch.cat(
        (positive.unsqueeze(-1), forward_scores), dim=-1), dim=-1) - positive
    backward_ce = torch.logsumexp(torch.cat(
        (positive.unsqueeze(-1), backward_scores), dim=-1), dim=-1) - positive
    per_positive = 0.5 * (forward_ce + backward_ce)
    loss = _stratified_mean(per_positive, right - left)
    return {
        "loss": loss,
        "positive_regions": left.new_tensor(positive_anchors.shape[0]),
        "sampled_negatives": (f_valid.sum() + b_valid.sum()).detach()
    }


def _hard_anchors_tensor(anchors, device, length):
    if (isinstance(anchors, np.ndarray) and anchors.dtype == np.int64 and anchors.ndim == 2
            and anchors.shape[1] == 2
            and np.all((anchors[:, 0] >= 0) & (anchors[:, 0] < anchors[:, 1]) & (anchors[:, 1] < length))
            and (len(anchors) < 2 or np.all((anchors[1:, 0] > anchors[:-1, 0]) | (
                (anchors[1:, 0] == anchors[:-1, 0]) & (anchors[1:, 1] > anchors[:-1, 1]))))):
        return torch.as_tensor(anchors, dtype=torch.long, device=device)
    return _checked_anchors(anchors, device, length)


def candidate_view(pairs, valid, logits, length):
    metadata = getattr(pairs, '_loss_candidates', None)
    try:
        if metadata is not None and metadata[0] is valid and metadata[1] == (
                pairs._version, valid._version) and metadata[2] == length:
            indices, selected = metadata[3:]
            return selected, logits.reshape(-1).index_select(0, indices)
    except RuntimeError:
        pass
    return _pairs_tensor(pairs[valid], logits.device, length), logits[valid]


def pair_loss(
    logits: Tensor,
    valid: Tensor,
    pairs: Tensor,
    truth_pairs: Any,
    length: int,
    *,
    span_boundaries: Iterable[int] = SPAN_BOUNDARIES,
) -> Tensor | dict[str, Tensor]:
    """Span/class-balanced BCE over valid candidate pairs only.

    Each occupied span stratum contributes equally. Positive and negative
    classes are averaged within a stratum if both exist; no large global
    positive multiplier is used. Targets are exact membership in original G,
    never its expanded positive retrieval regions. All pair types/spans survive.
    Empty G labels every candidate negative. An empty candidate set returns a
    differentiable zero, even when G contains pairs outside that candidate set.
    """
    if logits.shape != valid.shape or pairs.shape != (*logits.shape, 2):
        raise ValueError("logits, valid and pairs shapes do not agree")
    valid = valid.to(device=logits.device, dtype=torch.bool)
    pairs = pairs.to(device=logits.device, dtype=torch.long)
    keys = truth_pairs.true_pair_keys
    selected, scores = candidate_view(pairs, valid, logits, length)
    labels = _contains(keys, selected[:, 0] * length + selected[:, 1]).to(logits.dtype)
    element_loss = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    loss = _stratified_mean(element_loss, selected[:, 1] - selected[:, 0], labels, span_boundaries)
    return loss
