import sys

from exp import evaluate
from sweep2 import make

A = sys.argv[1:] or ["2", "4", "6", "7", "11"]
res = []
for alpha in (0.6, 0.75, 0.9, 1.0):
    for d0 in (0.6, 0.7, 0.8, 0.9):
        for ch in (1.2, 1.3, 1.4):
            m, rs = evaluate(A, f"a {alpha} d0 {d0} ch {ch}", transform=make(alpha, d0, False, chroma=ch))
            res.append((m, alpha, d0, ch, min(r["kept"] for r in rs)))
print("best:")
for r in sorted(res)[:8]:
    print("  ", r)
