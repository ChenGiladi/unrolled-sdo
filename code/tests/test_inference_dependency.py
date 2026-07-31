from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_exported_inference_imports_without_torch() -> None:
    root = Path(__file__).resolve().parents[1]
    program = r"""
import builtins
real_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == "torch" or name.startswith("torch."):
        raise RuntimeError("PyTorch import attempted")
    return real_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
import sdo_unroll
from sdo_unroll import find_events, gamma_kernel, infer_numpy
from sdo_unroll.data import SyntheticConfig, simulate_example
assert callable(find_events) and callable(gamma_kernel) and callable(infer_numpy)
assert SyntheticConfig is not None and callable(simulate_example)
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root)
    completed = subprocess.run(
        [sys.executable, "-c", program],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
