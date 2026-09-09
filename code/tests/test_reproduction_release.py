"""Protect immutable evidence and fail closed on incorrect release contents."""
import hashlib
import importlib.util
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[2]

def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def test_output_cannot_overwrite_frozen_inputs():
    runner = load('reproduce')
    for target in [ROOT/'data',ROOT/'code/results',ROOT/'experiments',ROOT/'reproduction_runs']:
        with pytest.raises(ValueError):
            runner.output_directory(str(target))

def test_existing_output_is_rejected(tmp_path, monkeypatch):
    runner = load('reproduce')
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    old = tmp_path/'reproduction_runs/old'
    old.mkdir(parents=True)
    with pytest.raises(ValueError): runner.output_directory(str(old))

def test_release_detects_changed_scientific_payload(tmp_path):
    verifier = load('verify_release')
    (tmp_path/'data.npz').write_bytes(b'frozen')
    digest = hashlib.sha256(b'frozen').hexdigest()
    (tmp_path/'SHA256SUMS.txt').write_text(digest+'  data.npz\n')
    assert verifier.verify(tmp_path) == 1
    (tmp_path/'data.npz').write_bytes(b'changed')
    with pytest.raises(ValueError,match='hash mismatch'): verifier.verify(tmp_path)

def test_manifest_rejects_escape_and_duplicates(tmp_path):
    verifier = load('verify_release')
    (tmp_path/'x').write_bytes(b'x')
    digest=hashlib.sha256(b'x').hexdigest()
    for body in [digest+'  ../outside\n',(digest+'  x\n')*2]:
        (tmp_path/'SHA256SUMS.txt').write_text(body)
        with pytest.raises(ValueError,match='Unsafe or duplicate'): verifier.verify(tmp_path)

def test_full_rerun_requires_exact_solver(tmp_path,monkeypatch):
    runner=load('reproduce')
    monkeypatch.setattr(runner,'CODE',tmp_path)
    with pytest.raises(ValueError,match='missing'): runner.require_solver()
    (tmp_path/'reference_sdo').mkdir()
    (tmp_path/'reference_sdo/sdo.py').write_text('# a different solver')
    with pytest.raises(ValueError,match='hash differs'): runner.require_solver()
