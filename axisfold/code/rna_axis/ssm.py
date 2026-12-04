"""Portable selective diagonal state-space layers.

This module does *not* implement the official Mamba architecture or its CUDA
kernels.  It provides a small, input-dependent diagonal SSM using only PyTorch.
The affine recurrence is evaluated with an odd/even divide-and-conquer scan:
O(L) elementwise work and O(log L) dependent stages, at fixed feature dimensions.
There is no Python loop over sequence positions and no dense attention matrix.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _scan_zero_initial(a: Tensor, b: Tensor) -> Tensor:
    """Inclusive affine scan with time in dimension zero and initial state zero."""
    length = a.shape[0]
    if length < 2:
        return b

    paired_length = length // 2
    even_a = a[0:2 * paired_length:2]
    even_b = b[0:2 * paired_length:2]
    odd_a = a[1:2 * paired_length:2]
    odd_b = b[1:2 * paired_length:2]

    # Compose successive transitions, not whole-length shifted arrays.
    odd_states = _scan_zero_initial(odd_a * even_a, odd_b + odd_a * even_b)
    all_even_a = a[0::2]
    all_even_b = b[0::2]
    preceding_odd = torch.cat((torch.zeros_like(b[:1]), odd_states), dim=0)
    even_states = all_even_b + all_even_a * preceding_odd[:all_even_a.shape[0]]
    interleaved = torch.stack((even_states[:paired_length], odd_states), dim=1)
    interleaved = interleaved.flatten(0, 1)
    if length % 2:
        interleaved = torch.cat((interleaved, even_states[-1:]), dim=0)
    return interleaved


class _AffineScan(torch.autograd.Function):
    """Same forward scan, with an O(L) analytic reverse recurrence.

    Only a and the returned states are saved, rather than the intermediates
    of the recursive composition graph. Backward uses ordinary Torch ops so
    higher-order gradients remain available (and are tested independently).
    """

    @staticmethod
    def forward(ctx, a: Tensor, b: Tensor) -> Tensor:
        states = _scan_zero_initial(a, b)
        ctx.save_for_backward(a, states)
        return states

    @staticmethod
    def backward(ctx, grad_states: Tensor) -> tuple[Tensor | None, Tensor | None]:
        a, states = ctx.saved_tensors
        # lambda[t] = grad_states[t] + a[t+1] * lambda[t+1]. The first
        # transition in reversed time has a zero preceding adjoint.
        reverse_a = torch.cat((torch.zeros_like(a[:1]), a[1:].flip(0)), dim=0)
        adjoint = _scan_zero_initial(reverse_a, grad_states.flip(0)).flip(0)
        grad_a = None
        if ctx.needs_input_grad[0]:
            previous = torch.cat((torch.zeros_like(states[:1]), states[:-1]), dim=0)
            grad_a = adjoint * previous
        return grad_a, adjoint if ctx.needs_input_grad[1] else None


def affine_scan(a: Tensor, b: Tensor) -> Tensor:
    """Zero-initialized scan along the sequence, with analytic reverse-mode gradients."""
    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _AffineScan.apply(a, b)
    return _scan_zero_initial(a, b) + a * 0


class SelectiveDiagonalSSM(nn.Module):
    """A stable diagonal recurrence with input-dependent write/read gates.

    This is a project-specific SSM, not an exact reproduction of Mamba.  The
    write update uses ``(1-a) * input * B`` so that the recurrent interpolation
    remains bounded for bounded inputs. The rates, step sizes, B and C are
    trainable; the step sizes and B/C gates depend on each input token.
    """

    def __init__(self, hidden_dim: int, state_dim: int = 8) -> None:
        super().__init__()
        if hidden_dim < 1 or state_dim < 1:
            raise ValueError("hidden_dim and state_dim must be positive")
        self.hidden_dim = int(hidden_dim)
        self.state_dim = int(state_dim)
        self.step = nn.Linear(hidden_dim, hidden_dim)
        self.read_write = nn.Linear(hidden_dim, 2 * state_dim)
        rates = torch.logspace(-3, 0, state_dim)
        self.log_rates = nn.Parameter(rates.log().repeat(hidden_dim, 1))
        self.skip = nn.Parameter(torch.ones(hidden_dim))
        nn.init.normal_(self.step.weight, std=0.02 / math.sqrt(hidden_dim))
        nn.init.constant_(self.step.bias, math.log(math.expm1(0.1)))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.hidden_dim:
            raise ValueError("SelectiveDiagonalSSM expects [length, hidden_dim]")
        if x.shape[0] == 0:
            return x
        work_dtype = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        u = x.to(work_dtype)
        step = F.softplus(self.step(x).to(work_dtype)).clamp(max=20.0)
        write, read = self.read_write(x).to(work_dtype).chunk(2, dim=-1)
        write, read = write.tanh(), read.tanh()
        rates = self.log_rates.to(work_dtype).clamp(-16.0, 8.0).exp()
        log_decay = -step.unsqueeze(-1) * rates.unsqueeze(0)
        decay = torch.exp(log_decay)
        # expm1 avoids cancellation for slowly decaying states.
        write_fraction = -torch.expm1(log_decay)
        drive = write_fraction * u.unsqueeze(-1) * write.unsqueeze(1)
        states = affine_scan(decay, drive)
        y = (states * read.unsqueeze(1)).sum(-1) / math.sqrt(self.state_dim)
        y = y + self.skip.to(work_dtype) * u
        return y.to(x.dtype)


class BidirectionalSSMBlock(nn.Module):
    """Pre-normalized bidirectional SSM with causal local filters and gates."""

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 8,
        local_kernel: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if local_kernel < 1:
            raise ValueError("local_kernel must be positive")
        self.local_kernel = int(local_kernel)
        self.norm = nn.LayerNorm(hidden_dim)
        self.input_projection = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.local = nn.Conv1d(hidden_dim, hidden_dim, local_kernel, groups=hidden_dim)
        self.forward_ssm = SelectiveDiagonalSSM(hidden_dim, state_dim)
        self.output_projection = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(hidden_dim)
        self.ff_in = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.ff_out = nn.Linear(2 * hidden_dim, hidden_dim)

    def _local_input(self, x: Tensor) -> Tensor:
        channels_first = x.transpose(0, 1).unsqueeze(0)
        channels_first = F.pad(channels_first, (self.local_kernel - 1, 0))
        return F.silu(self.local(channels_first).squeeze(0).transpose(0, 1))

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 2:
            raise ValueError("BidirectionalSSMBlock expects [length, hidden_dim]")
        if x.shape[0] == 0:
            return x
        u, gate = self.input_projection(self.norm(x)).chunk(2, dim=-1)
        forward = self.forward_ssm(self._local_input(u))
        backward = self.forward_ssm(self._local_input(u.flip(0))).flip(0)
        mixed = 0.5 * (forward + backward) * F.silu(gate)
        x = x + self.dropout(self.output_projection(mixed))
        value, ff_gate = self.ff_in(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.dropout(self.ff_out(value * F.silu(ff_gate)))
