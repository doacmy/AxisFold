"""Small runtime helpers; no global all-pairs operations."""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic hashes and sampling; some GPU scatter reductions can still
    # differ at the last floating-point bits. We do not claim bitwise CUDA parity.


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA requested but unavailable. Install a matching PyTorch build or use --device cpu.")
    return device


def set_threads(count: int) -> None:
    if count > 0:
        torch.set_num_threads(count)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path: str | Path, obj: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append_jsonl(path: str | Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def atomic_torch_save(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> dict:
    # Checkpoints contain only tensors and primitive containers. No unrestricted
    # pickle loading is needed, even for optimizer/resume state.
    obj = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(obj, dict):
        raise ValueError("This is not a compatible RNA Axis Blocks checkpoint")
    if obj.get("format") != "p2e4f0_df_slim_v1":
        raise ValueError("Expected a standalone P2E4F0-DF checkpoint")
    return obj


class Timer:

    def __init__(self, device: torch.device, enabled: bool = True):
        self.device, self.enabled = device, enabled
        self.start = time.perf_counter()
        self.last = self.start
        self.times: dict[str, float] = {}

    def mark(self, name: str) -> None:
        if self.enabled:
            sync(self.device)
        now = time.perf_counter()
        self.times[name] = now - self.last
        self.last = now

    def finish(self) -> dict[str, float]:
        if self.enabled:
            sync(self.device)
        self.times["total_seconds"] = time.perf_counter() - self.start
        return self.times
