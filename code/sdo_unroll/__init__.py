"""Physics-constrained unrolling for sparse spectroscopy pulse recovery.

The exported NumPy/SciPy inference path is importable without PyTorch. Training
classes are loaded lazily only when one of their public names is requested.
"""

from .inference import find_events, infer_numpy
from .physics import gamma_kernel

__all__ = ["FullSDOUnroll", "SDOUnroll", "gamma_kernel", "infer_numpy", "find_events"]


def __getattr__(name: str):
    if name in {"FullSDOUnroll", "SDOUnroll"}:
        from .model import FullSDOUnroll, SDOUnroll

        return {
            "FullSDOUnroll": FullSDOUnroll,
            "SDOUnroll": SDOUnroll,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
