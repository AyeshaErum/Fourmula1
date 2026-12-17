import sys

from exp import evaluate
from sweep2 import make

A = sys.argv[1:] or ["2", "4", "6", "7", "11"]
res = []
for d0, ch, L in [(0.9, 1.1, 60), (0.9, 1.15, 60), (0.95, 1.1, 60), (0.95, 1.2, 60), (1.0, 1.1, 60), (1.0, 1.2, 60),
                  (0.9, 1.2, 50), (0.9, 1.2, 55), (0.9, 1.2, 65), (0.9, 1.2, 70)]:
    m, rs = evaluate(A, f"a 1 d0 {d0} ch {ch} L {L}", transform=make(1.0, d0, False, L=L, chroma=ch))
    res.append((round(m, 3), d0, ch, L, round(min(r["kept"] for r in rs), 3)))
for r in sorted(res)[:5]:
    print("  ", r)
