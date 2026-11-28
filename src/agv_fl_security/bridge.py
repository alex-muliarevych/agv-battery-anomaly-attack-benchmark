"""Tensor array <-> flat update adapter for future TensorFlow/Keras V7 integration.

The adapter never imports TensorFlow. It is compatible with arrays returned by
Keras model.get_weights(); server/global and client/local snapshots must align.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TensorLayout:
    shapes: tuple[tuple[int, ...], ...]
    dtypes: tuple[str, ...]


def flatten_weights(weights: list[np.ndarray]) -> tuple[np.ndarray, TensorLayout]:
    if not weights:
        raise ValueError("no weight tensors")
    arrays = [np.asarray(w) for w in weights]
    if not all(np.issubdtype(w.dtype, np.floating) and np.isfinite(w).all() for w in arrays):
        raise ValueError("all weights must be finite floating point tensors")
    layout = TensorLayout(tuple(w.shape for w in arrays), tuple(w.dtype.str for w in arrays))
    return np.concatenate([w.ravel().astype(np.float64) for w in arrays]), layout


def restore_weights(vector: np.ndarray, layout: TensorLayout) -> list[np.ndarray]:
    v = np.asarray(vector, dtype=np.float64)
    n = sum(int(np.prod(s)) for s in layout.shapes)
    if v.ndim != 1 or v.size != n or not np.isfinite(v).all():
        raise ValueError("flat vector doesn't match layout")
    result, offset = [], 0
    for shape, dtype in zip(layout.shapes, layout.dtypes):
        size = int(np.prod(shape))
        result.append(v[offset : offset + size].reshape(shape).astype(np.dtype(dtype)))
        offset += size
    return result


def compute_delta(global_weights: list[np.ndarray], local_weights: list[np.ndarray]):
    g, layout = flatten_weights(global_weights)
    l, other = flatten_weights(local_weights)
    if layout.shapes != other.shapes:
        raise ValueError("global and local shapes differ")
    return l - g, layout


def apply_delta(global_weights: list[np.ndarray], delta: np.ndarray) -> list[np.ndarray]:
    base, layout = flatten_weights(global_weights)
    if np.asarray(delta).shape != base.shape:
        raise ValueError("delta shape mismatch")
    return restore_weights(base + np.asarray(delta), layout)
