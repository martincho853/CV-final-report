"""Check that the Reck and Clements decompositions in meshes.py are correct.

For each size N and several random (Haar) unitaries U:
  1. compute the circuit (reck / clements),
  2. multiply the circuit back out (build),
  3. compare with U (largest entry of |A - U|),
  4. count the depth (number of layers) and compare with theory.

Run:  python check.py   (meshes.py must be in the same folder)
"""
import numpy as np
from scipy.stats import unitary_group
from meshes import reck, clements, build, depth

rng = np.random.default_rng(1)       # fixed seed, so results are reproducible
sizes = [3, 5, 8, 12, 16, 20]
trials = 20                          # random unitaries per size

print(f"{'N':>3} | {'Reck max error':>14} {'depth':>5} {'(2N-3)':>6} | "
      f"{'Clements max error':>18} {'depth':>5} {'(N)':>4}")
print("-" * 70)

worst = 0.0
for N in sizes:
    err_r = err_c = 0.0
    for _ in range(trials):
        U = unitary_group.rvs(N, random_state=rng)

        D, cells = reck(U)
        err_r = max(err_r, np.abs(build(N, D, cells) - U).max())
        d_r = depth(N, cells)

        D, cells = clements(U)
        err_c = max(err_c, np.abs(build(N, D, cells) - U).max())
        d_c = depth(N, cells)

    worst = max(worst, err_r, err_c)
    print(f"{N:>3} | {err_r:>14.1e} {d_r:>5} {2*N-3:>6} | "
          f"{err_c:>18.1e} {d_c:>5} {N:>4}")

print("-" * 70)
print(f"Worst reconstruction error over all runs: {worst:.1e}")
