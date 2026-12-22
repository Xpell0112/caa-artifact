"""E6 - Relational test AND cut cost under average and complete linkage (all six settings).

To check that the finding is not an artifact of one linkage rule, we rebuild the tree over the SAME
base-cluster centroids with three linkages:
  - size-weighted Ward (reference, = the paper's tree);
  - average  (size-weighted group average / UPGMA; carries base-cluster sizes, as Ward does);
  - complete (max-distance; has NO size notion -- stated as such),
and recompute (a) the partial rho with a document-blocked CI and (b) the linkage-cut vs flat cut
cost, for every (dataset x encoder). Same pairs, same gold, same estimator. Deterministic (seed 42).
Output: json/e6_linkage_robustness.json, tex/e6_linkage_robustness.tex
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

LINKAGES = ["ward_weighted", "average", "complete"]


def main():
    rows = []
    for dsn in cm.DATASETS:
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, lab, cent, Zw, L, meta, n = c["P"], c["lab"], c["cent"], c["Zw"], c["L"], c["meta"], c["n"]
            sizes = np.bincount(lab, minlength=len(cent)).astype(float)
            rng = np.random.default_rng(cm.SEED)
            a, b = cm.shared_pairs(n, rng)
            gold = cm.gdist_vec(L, a, b)
            cos = np.sum(P[a] * P[b], axis=1)
            for method in LINKAGES:
                if method == "ward_weighted":
                    Z, cophM = Zw, c["cophM"]
                else:
                    Z = cm.lw_linkage(cent, sizes, method)
                    cophM = cm.cophM_from(Z, cent)
                rho = cm.partial_spearman(cophM[lab[a], lab[b]], cos, gold)
                lo, hi, _ = cm.doc_blocked_ci(cophM, lab, P, L, n, np.random.default_rng(cm.SEED + 11))
                cc = cm.cut_cost(Z, lab, P, L, meta)
                r = dict(dataset=dsn, encoder=enc, linkage=method, rho=round(float(rho), 4),
                         ci=[round(lo, 4), round(hi, 4)], ci_excludes_0=bool(lo > 0 or hi < 0),
                         ward_cost=cc["ward_cost"], flat_cost=cc["flat_cost"], pct_worse=cc["pct_worse"],
                         size_weighted=bool(method != "complete"))
                rows.append(r)
                print(f"E6 {dsn}/{enc}/{method}: rho={rho:.4f} CI[{lo:.4f},{hi:.4f}] "
                      f"cut {cc['pct_worse']:+.1f}%", flush=True)
    cm.write_json("e6_linkage_robustness", dict(experiment="E6", linkages=LINKAGES, cells=rows))
    lines = [r"\begin{tabular}{lllcc}", r"\toprule",
             r"Dataset & Enc. & Linkage & partial $\rho$ [95\% CI] & cut vs flat \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset']} & {r['encoder']} & {r['linkage'].replace('_',' ')} & "
                     f"{r['rho']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] & {r['pct_worse']:+.1f}\\% \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e6_linkage_robustness", "\n".join(lines))
    print("E6 done.")


if __name__ == "__main__":
    main()
