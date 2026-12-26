"""Load checkpoints with PyTorch's restricted unpickler (weights_only=True).

The original loader, swarm.evaluation.load_policy, uses weights_only=False, which can run code from a crafted
file. This module rebuilds the same policy from a checkpoint read by the restricted unpickler instead. The only
globals allowed beyond PyTorch's defaults are the NumPy functions that rebuild plain arrays, which some archived
checkpoints contain. Hash checks and pipeline.pickle_scan still run first. This lowers the risk; it does not make
an untrusted file safe to open, so keep research tools on trusted weights in the isolated research container.
"""
from pathlib import Path

import numpy as np
import torch

from .pickle_scan import check

try:  # NumPy 2 keeps the old path as an alias; pickles name whichever wrote them.
    from numpy._core import multiarray as _ma2
except ImportError:  # pragma: no cover - NumPy 1
    _ma2 = None
from numpy.core import multiarray as _ma1

ROOT = Path(__file__).resolve().parents[1]
NUMPY_GLOBALS = [np.ndarray, np.dtype, _ma1._reconstruct, _ma1.scalar] + (
    [_ma2._reconstruct, _ma2.scalar] if _ma2 is not None else [])
# Plain numeric dtypes only: object arrays, which could carry arbitrary objects, stay refused.
NUMPY_GLOBALS += [type(np.dtype(t)) for t in ("bool", "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32",
                                               "uint64", "float16", "float32", "float64")]


def load_checkpoint(path, device="cpu"):
    """Scan, then load with the restricted unpickler. Raises on anything outside tensors and plain arrays."""
    check(path)
    with torch.serialization.safe_globals(NUMPY_GLOBALS):
        return torch.load(path, map_location=device, weights_only=True)


def load_policy(path, device="cpu"):
    """Same result as swarm.evaluation.load_policy, without unrestricted unpickling."""
    from swarm.algorithms import make_algorithm
    from swarm.compat import compatibility_report

    checkpoint = load_checkpoint(path, device)
    if checkpoint.get("schema_version") != 2:
        raise ValueError("Unsupported checkpoint schema")
    agent_state = checkpoint.get("agent") or {}
    variant = agent_state.get("variant") if isinstance(agent_state, dict) else None
    agent = make_algorithm(checkpoint["algorithm"], checkpoint["config"]["train"], device, variant)
    agent.load_state_dict(agent_state, training=False)
    checkpoint["compatibility"] = compatibility_report(checkpoint, ROOT)
    return agent, checkpoint
