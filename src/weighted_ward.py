"""Canonical size-weighted Ward linkage over cluster centroids.

True Ward merges the pair minimizing the ESS increase
    dESS(a,b) = [n_a n_b / (n_a + n_b)] * ||c_a - c_b||^2
carried through every merge with the real underlying sizes n. Running scipy's Ward directly on
centroids treats each as n=1, which only equals true Ward when all base clusters are equal-sized.
This module implements the correct weighted recurrence (exact dESS recomputed from current
centroids + sizes each step) and returns a scipy-format linkage matrix usable with
fcluster / cophenet.

Validated (see unit_test_equal_size) against scipy on an equal-size case, where the two must agree
exactly.
"""

# Pin BLAS / OpenMP to a single thread BEFORE numpy is imported, for reproducible k-means and
# to avoid a native OpenBLAS thread-metadata crash in the SVD path on many-core machines.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import numpy as np


def build(centroids, sizes):
    """Weighted Ward linkage over `centroids` with per-centroid `sizes`.
    Returns a scipy-format linkage matrix Z (columns: child1, child2, height, n_leaves)."""
    C = np.asarray(centroids, dtype=np.float64).copy()
    w = np.asarray(sizes, dtype=np.float64)
    m = len(C)
    active = {i: [C[i].copy(), float(w[i]), frozenset([i])] for i in range(m)}
    Z = []
    nxt = m
    for _ in range(m - 1):
        ids = list(active.keys())
        best = np.inf
        bi = bj = None
        for x in range(len(ids)):
            ia = ids[x]
            ca, na, _ = active[ia]
            for y in range(x + 1, len(ids)):
                ib = ids[y]
                cb, nb, _ = active[ib]
                dess = (na * nb / (na + nb)) * np.sum((ca - cb) ** 2)
                if dess < best:
                    best = dess
                    bi, bj = ia, ib
        ca, na, la = active[bi]
        cb, nb, lb = active[bj]
        newc = (na * ca + nb * cb) / (na + nb)
        newl = la | lb
        Z.append([bi, bj, best, len(newl)])
        del active[bi]
        del active[bj]
        active[nxt] = [newc, na + nb, newl]
        nxt += 1
    Z = np.array(Z, dtype=float)
    Z[:, 2] = np.maximum.accumulate(Z[:, 2])   # enforce monotone heights (Ward has no inversions)
    return Z


def unit_test_equal_size():
    """Correctness check: with all sizes equal, weighted Ward == scipy Ward topology."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.metrics import adjusted_rand_score as ARI
    rng = np.random.RandomState(0)
    C = rng.randn(60, 10)
    Zw = build(C, np.ones(60))
    Zs = linkage(C, method="ward")
    ok = all(ARI(fcluster(Zw, t=k, criterion="maxclust"),
                 fcluster(Zs, t=k, criterion="maxclust")) > 0.999 for k in [3, 5, 10, 20])
    return ok


if __name__ == "__main__":
    print("weighted_ward equal-size unit test:", "PASS" if unit_test_equal_size() else "FAIL")
