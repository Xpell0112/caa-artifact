"""E4 - Multiplicity correction on the 14 resolution-wise AMI comparisons.

The partition-quality comparison spans 14 (dataset x encoder x resolution) cells, which calls for a
multiple-testing correction. For each cell we compute a paired item bootstrap of delta = tree_AMI -
flat_AMI, derive a two-sided bootstrap p-value, then apply Benjamini-Hochberg (FDR) and Holm (FWER)
corrections across the 14 cells and report which survive at q / alpha = 0.05. Deterministic
(seed 42, NBOOT=1000). Output: json/e4_multiplicity.json, tex/e4_multiplicity.tex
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
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_mutual_info_score as AMI
from scipy.cluster.hierarchy import fcluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm


def bh_fdr(pvals):
    p = np.asarray(pvals); m = len(p); order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = p[i] * m / (rank + 1)
        prev = min(prev, val)
        adj[i] = min(prev, 1.0)
    return adj


def holm(pvals):
    p = np.asarray(pvals); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        val = p[i] * (m - rank)
        run = max(run, val)
        adj[i] = min(run, 1.0)
    return adj


def main():
    cells = []
    for dsn in cm.DATASETS:
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, lab, Zw, meta, n = c["P"], c["lab"], c["Zw"], c["meta"], c["n"]
            rng = np.random.default_rng(cm.SEED)
            for lv in meta["levels"]:
                g = np.asarray(meta["gold"][lv]); k = len(set(g.tolist()))
                tree_lab = fcluster(Zw, t=k, criterion="maxclust")[lab]
                flat_lab = KMeans(k, random_state=cm.SEED, n_init=5).fit_predict(P)
                tree_ami, flat_ami = AMI(g, tree_lab), AMI(g, flat_lab)
                deltas = np.empty(cm.NBOOT)
                for i in range(cm.NBOOT):
                    s = rng.integers(0, n, n)
                    deltas[i] = AMI(g[s], tree_lab[s]) - AMI(g[s], flat_lab[s])
                delta = float(tree_ami - flat_ami)
                frac_le = float(np.mean(deltas <= 0)); frac_ge = float(np.mean(deltas >= 0))
                p = min(1.0, 2.0 * min(frac_le, frac_ge))
                lo, hi = np.percentile(deltas, [2.5, 97.5])
                cells.append(dict(dataset=dsn, encoder=enc, resolution=lv, k=int(k),
                                  tree_ami=round(float(tree_ami), 4), flat_ami=round(float(flat_ami), 4),
                                  delta=round(delta, 4), ci=[round(float(lo), 4), round(float(hi), 4)],
                                  raw_p=round(p, 4)))
                print(f"E4 {dsn}/{enc}/{lv}: d={delta:+.4f} p={p:.4f}", flush=True)
    praw = [c["raw_p"] for c in cells]
    fdr = bh_fdr(praw); hol = holm(praw)
    for c, f, h in zip(cells, fdr, hol):
        c["p_bh"] = round(float(f), 4); c["p_holm"] = round(float(h), 4)
        c["survives_bh_05"] = bool(f < 0.05); c["survives_holm_05"] = bool(h < 0.05)
    n_bh = sum(c["survives_bh_05"] for c in cells); n_holm = sum(c["survives_holm_05"] for c in cells)
    cm.write_json("e4_multiplicity", dict(experiment="E4", n_cells=len(cells),
                                          n_survive_bh=n_bh, n_survive_holm=n_holm, cells=cells))
    lines = [r"\begin{tabular}{lllcccc}", r"\toprule",
             r"Dataset & Enc. & Res. & $\Delta$AMI & raw $p$ & BH $q$ & Holm \\", r"\midrule"]
    for c in cells:
        star = r"$^\star$" if c["survives_bh_05"] else ""
        lines.append(f"{c['dataset']} & {c['encoder']} & {c['resolution']} & {c['delta']:+.3f}{star} & "
                     f"{c['raw_p']:.3f} & {c['p_bh']:.3f} & {c['p_holm']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e4_multiplicity", "\n".join(lines))
    print(f"\nE4 done: {n_bh}/{len(cells)} survive BH(.05), {n_holm}/{len(cells)} survive Holm(.05).")


if __name__ == "__main__":
    main()
