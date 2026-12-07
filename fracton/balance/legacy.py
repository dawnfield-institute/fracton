"""Ξ-calc v1, FROZEN. A verbatim port of the published CA embedding (dawn-field-theory
papers/standalone/cellular_automata_xi_clustering/Code/core/pac_embedding.py, PACEmbedder.embed_rule, Dec 2025),
kept runnable so the published number can be reproduced and v2 read beside it. Never edit: the weights below are
the v1 choice that dawn-field-theory exp_13 found makes the 1.057 clustering metric-dependent. Use
fracton.balance.balance_reading for new work.
"""
from __future__ import annotations

import numpy as np

from .eca import evolve


def _entropy(history: np.ndarray) -> float:
    densities = history.mean(axis=1)
    hist, _ = np.histogram(densities, bins=20, range=(0, 1), density=True)
    hist = hist[hist > 0]
    if len(hist) == 0:
        return 0.0
    hist = hist / hist.sum()
    return -np.sum(hist * np.log2(hist + 1e-10))


def _block_entropy(history: np.ndarray, block_size: int = 3) -> float:
    steps, width = history.shape
    counts = {}
    for t in range(steps):
        for i in range(width - block_size + 1):
            key = tuple(history[t, i:i + block_size])
            counts[key] = counts.get(key, 0) + 1
    total = sum(counts.values())
    probs = np.array(list(counts.values())) / total
    return -np.sum(probs * np.log2(probs + 1e-10))


def _mutual_information(history: np.ndarray, lag: int = 1) -> float:
    width = history.shape[1]
    joint = {}
    for t in range(len(history) - lag):
        for i in range(width):
            key = (history[t, i], history[t + lag, i])
            joint[key] = joint.get(key, 0) + 1
    total = sum(joint.values())
    p_x = np.zeros(2); p_y = np.zeros(2)
    for (x, y), c in joint.items():
        p_x[x] += c; p_y[y] += c
    p_x /= total; p_y /= total
    mi = 0.0
    for (x, y), c in joint.items():
        p_xy = c / total
        if p_xy > 0 and p_x[x] > 0 and p_y[y] > 0:
            mi += p_xy * np.log2(p_xy / (p_x[x] * p_y[y]))
    return mi


def _structure_factor(history: np.ndarray) -> float:
    h = history.astype(float)
    steps = h.shape[0]
    spectra = [np.abs(np.fft.fft(row - row.mean())) ** 2 for row in h[steps // 2:]]
    avg = np.mean(spectra, axis=0)
    non_dc = avg[1:len(avg) // 2]
    if len(non_dc) == 0 or np.mean(non_dc) == 0:
        return 0.0
    return np.max(non_dc) / (np.mean(non_dc) + 1e-10)


def v1_coordinates(history: np.ndarray) -> dict:
    """v1's (P, A, xi) for a CA history of shape (steps, width), exactly as published."""
    history = np.asarray(history, dtype=np.uint8)
    entropy = _entropy(history)
    block_entropy = _block_entropy(history)
    mutual_info = _mutual_information(history)
    structure = _structure_factor(history)
    norm_entropy = min(entropy / np.log2(20), 1.0)
    potential = 1.0 - norm_entropy
    actualization = 0.5 * mutual_info + 0.3 * min(structure / 10, 1.0) + 0.2 * (block_entropy / 8)
    actualization = min(actualization, 1.0)
    total = potential + actualization
    if total > 0:
        potential /= total
        actualization /= total
    xi = abs(potential - actualization) / (potential + actualization + 1e-10)
    return {"potential": float(potential), "actualization": float(actualization), "xi": float(xi)}


def pa_ratio_v1(history: np.ndarray) -> float:
    """v1's P/A ratio (P / (A + 1e-10)), as published."""
    c = v1_coordinates(history)
    return c["potential"] / (c["actualization"] + 1e-10)


def pa_ratio_v1_rule(rule: int, width: int = 101, steps: int = 200) -> float:
    """v1 under the paper's settings: single centre cell, width 101, 200 steps."""
    return pa_ratio_v1(evolve(rule, width, steps, init="single"))
