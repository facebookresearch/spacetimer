# Copyright (c) Meta Platforms, Inc. and affiliates.

"""Compare generated vision.mp4 files with references: md5, else mean per-frame PSNR (decoded RGB) against a threshold.

usage: compare.py <outputs> <references> [threshold dB, or name=dB,... per request]
"""

import hashlib
import sys
from pathlib import Path

import av
import numpy as np


def frames(path: Path) -> np.ndarray:
    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(c.streams.video[0])]).astype(np.float64)


if len(sys.argv) < 3:
    print("usage: compare.py <outputs> <references> [threshold dB, or name=dB,... per request]", file=sys.stderr)
    sys.exit(2)
out, ref = Path(sys.argv[1]), Path(sys.argv[2])
spec = sys.argv[3] if len(sys.argv) > 3 else "40"
thresholds = dict(t.split("=") for t in spec.split(",")) if "=" in spec else {}
refs = sorted(ref.glob("*/vision.mp4"))
if not refs:
    print(f"RESULT: FAIL (no reference */vision.mp4 found under {ref})", file=sys.stderr)
    sys.exit(1)
failed = []
for r in refs:
    o = out / r.parent.name / "vision.mp4"
    if not o.exists():
        print(f"{r.parent.name}: MISSING output")
        failed.append(r.parent.name)
        continue
    md5o, md5r = (hashlib.md5(p.read_bytes()).hexdigest() for p in (o, r))
    if md5o == md5r:
        print(f"{r.parent.name}: md5 IDENTICAL {md5o}")
        continue
    a, b = frames(o), frames(r)
    if a.shape != b.shape:
        print(f"{r.parent.name}: shape {a.shape} != reference {b.shape}")
        failed.append(r.parent.name)
        continue
    mse = ((a - b) ** 2).reshape(len(a), -1).mean(1)
    psnr = np.where(mse == 0, np.inf, 10 * np.log10(255.0**2 / np.maximum(mse, 1e-12)))
    mean = float(psnr[np.isfinite(psnr)].mean()) if np.isfinite(psnr).any() else float("inf")
    limit = float(thresholds.get(r.parent.name, spec if not thresholds else "inf"))
    ok = mean >= limit
    failed += [] if ok else [r.parent.name]
    print(
        f"{r.parent.name}: md5 differs ({md5o} vs {md5r}); per-frame PSNR min {psnr.min():.2f} mean {mean:.2f} dB: "
        f"{'PASS' if ok else 'FAIL'} (threshold {limit:g} dB)"
    )
print("RESULT:", f"FAIL ({', '.join(failed)})" if failed else "PASS")
sys.exit(1 if failed else 0)
