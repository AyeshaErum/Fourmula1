import sys
import time

from exp import evaluate

A = sys.argv[1:] or ["2", "4", "6", "7", "11"]
t = time.time()
evaluate(A, "baseline")
print(f"({time.time() - t:.1f}s per eval)")
evaluate(A, "cap 245", cap=245)
evaluate(A, "refl 0.05", refl=0.05)
evaluate(A, "refl 0.3", refl=0.3)
for L in (40, 50, 70, 80, 90):
    for c in (1.0, 1.1, 1.2):
        evaluate(A, f"L {L} chroma {c}", L=L, chroma=c)
