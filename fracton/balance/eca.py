"""Minimal elementary cellular automaton (periodic, vectorised), for the balance regression suite."""
from __future__ import annotations

from typing import Optional, Union

import numpy as np


def rule_table(rule: int) -> np.ndarray:
    if not 0 <= rule <= 255:
        raise ValueError("rule must be in 0..255")
    return np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)


def evolve(rule: int, width: int, steps: int, init: Union[str, np.ndarray] = "random",
           seed: Optional[int] = None) -> np.ndarray:
    """History of shape (steps, width), row 0 the initial state. init: 'random', 'single' or an array."""
    table = rule_table(rule)
    if isinstance(init, str):
        if init == "single":
            state = np.zeros(width, dtype=np.uint8); state[width // 2] = 1
        elif init == "random":
            state = np.random.default_rng(seed).integers(0, 2, width, dtype=np.uint8)
        else:
            raise ValueError(f"unknown init {init!r}")
    else:
        state = np.asarray(init, dtype=np.uint8)
        width = state.size
    hist = np.zeros((steps, width), dtype=np.uint8)
    hist[0] = state
    for t in range(1, steps):
        idx = (np.roll(state, 1) << 2) | (state << 1) | np.roll(state, -1)
        state = table[idx]
        hist[t] = state
    return hist


def mirror(rule: int) -> int:
    """Left-right reflection of an ECA rule."""
    t = rule_table(rule)
    out = 0
    for i in range(8):
        l, c, r = (i >> 2) & 1, (i >> 1) & 1, i & 1
        out |= int(t[(r << 2) | (c << 1) | l]) << i
    return out


def complement(rule: int) -> int:
    """0/1 conjugation of an ECA rule."""
    t = rule_table(rule)
    out = 0
    for i in range(8):
        out |= (1 - int(t[7 - i])) << i
    return out


def inequivalent_rules() -> list:
    """The 88 representatives (minimum of each mirror/complement class)."""
    reps = set()
    for r in range(256):
        reps.add(min(r, mirror(r), complement(r), mirror(complement(r))))
    return sorted(reps)
