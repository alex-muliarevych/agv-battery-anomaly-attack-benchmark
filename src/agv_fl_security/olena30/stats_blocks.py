"""Corrected bootstrap for Change 30 (protocol amendment A30-1).

Seeds are training replicates on the SAME data windows, so a replicate draws seeds with replacement and, for each
client independently, ONE circular moving-block draw of windows (block length 3) that is shared by all drawn seeds.
"""
from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

N_BOOT = 2000
RNG_SEED = 30030
BLOCK = 3


def _block_draw(n: int, rng: np.random.Generator, block: int = BLOCK) -> np.ndarray:
    """Circular moving-block bootstrap of positions 0..n-1 (length n)."""
    if n <= 0:
        return np.empty(0, dtype=int)
    b = max(1, min(block, n))
    n_blocks = int(np.ceil(n / b))
    starts = rng.integers(0, n, size=n_blocks)
    idx = (starts[:, None] + np.arange(b)[None, :]) % n
    return idx.ravel()[:n]


def block_boot_ci(
    df: pd.DataFrame,
    value_cols: Sequence[str],
    seed_col: str = "seed",
    client_col: str = "client",
    window_col: str = "window",
    ratio: Optional[tuple] = None,
    n_boot: int = N_BOOT,
    rng_seed: int = RNG_SEED,
    block: int = BLOCK,
    alpha: float = 0.05,
) -> Dict[str, Dict[str, float]]:
    """Point estimate (mean over cells) and percentile CI for each column in ``value_cols``.

    ``ratio=(num_col, den_col)`` additionally returns the ratio of means under the same draws (key ``"ratio"``).
    Rows are (seed, client, window) cells; missing cells are simply absent from a draw.
    """
    rng = np.random.default_rng(rng_seed)
    cols = list(value_cols) + (list(ratio) if ratio else [])
    uniq = list(dict.fromkeys(cols))  # a ratio column may also be a value column
    pos = [uniq.index(c) for c in cols]
    seeds = np.array(sorted(df[seed_col].unique()))
    clients = sorted(df[client_col].unique())
    windows = {c: np.array(sorted(df.loc[df[client_col] == c, window_col].unique())) for c in clients}
    # cube[c] : dict (seed, window) -> row vector
    keys = [seed_col, client_col, window_col]
    sub = df[keys + uniq]
    vals = sub[uniq].to_numpy(dtype=np.float64)[:, pos]
    lookup = {tuple(k): v for k, v in zip(sub[keys].itertuples(index=False, name=None), vals)}

    def estimate(seed_draw: Iterable, win_draw: Dict) -> np.ndarray:
        acc = np.zeros(len(cols))
        n = 0
        for s in seed_draw:
            for c in clients:
                for w in win_draw[c]:
                    v = lookup.get((s, c, w))
                    if v is not None and np.all(np.isfinite(v)):
                        acc += v
                        n += 1
        return acc / max(n, 1)

    point = estimate(seeds, windows)
    draws = np.empty((n_boot, len(cols)))
    for b in range(n_boot):
        sd = rng.choice(seeds, size=len(seeds), replace=True)
        wd = {c: windows[c][_block_draw(len(windows[c]), rng, block)] for c in clients}
        draws[b] = estimate(sd, wd)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    out = {c: {"est": float(point[i]), "lo": float(lo[i]), "hi": float(hi[i])} for i, c in enumerate(value_cols)}
    if ratio:
        i_n, i_d = len(value_cols), len(value_cols) + 1
        r_draw = draws[:, i_n] / draws[:, i_d]
        out["ratio"] = {"est": float(point[i_n] / point[i_d]), "lo": float(np.quantile(r_draw, alpha / 2)),
                        "hi": float(np.quantile(r_draw, 1 - alpha / 2))}
    return out
