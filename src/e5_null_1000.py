"""E5 - Shuffled-leaf null with 1,000 permutations.

For the six neural cells, recompute the point partial rho and the shuffled-leaf null with 1,000
permutations (a tighter null than a 100-permutation screen), giving an updated z and permutation
p-value. Same estimator, same pairs, same weighted tree as the main relational test. Deterministic
(seed 42). Output: json/e5_null_1000.json, tex/e5_null_1000.tex
"""

# Pin BLAS / OpenMP to a single thread BEFORE numpy is imported, for reproducible k-means and
# to avoid a native OpenBLAS thread-metadata crash in the SVD path on many-core machines.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm


def main():
    rows = []
    for dsn in cm.DATASETS:
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            rng = np.random.default_rng(cm.SEED)
            a, b = cm.shared_pairs(c["n"], rng)
            gold = cm.gdist_vec(c["L"], a, b)
            cos = np.sum(c["P"][a] * c["P"][b], axis=1)
            res = cm.null_z(c["cophM"], c["lab"], cos, gold, a, b,
                            np.random.default_rng(cm.SEED + 7), nperm=cm.NULL_BIG)
            res.update(dataset=dsn, encoder=enc)
            rows.append(res)
            print(f"E5 {dsn}/{enc}: rho={res['rho']:.4f} null_mean={res['null_mean']:.4f} "
                  f"z({cm.NULL_BIG})={res['z']:.1f} perm_p={res['perm_p']:.4f}", flush=True)
    cm.write_json("e5_null_1000", dict(experiment="E5", nperm=cm.NULL_BIG, cells=rows))
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Enc. & $\rho$ & null mean & $z$ (1000 perm) \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset']} & {r['encoder']} & {r['rho']:.3f} & {r['null_mean']:.3f} & {r['z']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e5_null_1000", "\n".join(lines))
    print("E5 done.")


if __name__ == "__main__":
    main()
