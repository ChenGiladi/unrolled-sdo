"""Check the release allowlist and SHA-256 hashes without third-party packages."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent

def verify(root: Path = ROOT, manifest: str = 'SHA256SUMS.txt') -> int:
    root = root.resolve()
    seen = set()
    errors = []
    for line in (root / manifest).read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        digest, relative = line.split('  ', 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path == root or relative in seen:
            raise ValueError(f'Unsafe or duplicate manifest path: {relative}')
        seen.add(relative)
        if len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
            raise ValueError(f'Invalid SHA-256 for {relative}')
        if not path.is_file():
            errors.append(f'missing: {relative}')
        elif hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            errors.append(f'hash mismatch: {relative}')
    if not seen:
        raise ValueError('Empty release manifest')
    if errors:
        raise ValueError('\n'.join(errors))
    return len(seen)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(f'RELEASE_INTEGRITY: PASS ({verify(args.root)} files)')
