"""E10 - Tree-side seed variability (the twin of E3's flat-side band).

E3 reports how much the flat baseline moves with its seed. This reports how much the *tree* side
moves with its seed. For each of the six (dataset x encoder) cells, refit the base k-means (K=300)
AND the size-weighted Ward tree with NSEED=20 different seeds. Each time, record the relational
partial rho (conditioned on cosine) on ONE fixed pair sample, so the spread reflects clustering/tree
variability only, not pair sampling. For DBpedia and 20NG also record the Ward cut cost per seed.
The pipeline (L2 -> KMeans(300) -> size-weighted Ward) is identical to the main one; only the seed
varies. The cached seed-42 cell is reported as a reference point. Output: json/e10_tree_seed.json
"""

# Pin BLAS / OpenMP to a single thread BEFORE numpy is imported, for reproducible k-means and
# to avoid a native OpenBLAS thread-metadata crash in the SVD path on many-core machines.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import numpy as np
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans
from scipy.cluster.hierarchy import fcluster

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import weighted_ward as ww

NSEED = 3 if cm.FAST else 20


def tree_rho_and_cost(Xn, P, cent_a, cent_b, cos, gold, L, meta, seed, want_cost):
    # n_init=3 per seed for the variability refits (the cached canonical tree used n_init=10);
    # best-of-3 per seed keeps the ~1h time box and gives a slightly conservative spread.
    km = KMeans(cm.K, random_state=seed, n_init=(2 if cm.FAST else 3)).fit(Xn)
    sizes = np.bincount(km.labels_, minlength=cm.K).astype(float)
    Zw = ww.build(km.cluster_centers_, sizes)
    cophM = cm.cophM_from(Zw, km.cluster_centers_)
    coph = cophM[km.labels_[cent_a], km.labels_[cent_b]]
    rho = cm.partial_spearman(coph, cos, gold)
    wc = None
    if want_cost:
        cost, nk = cm._cost_fn(L, meta)
        wc = float(cost(fcluster(Zw, t=nk, criterion="maxclust")[km.labels_]))
    return float(rho), wc


def main():
    seeds = list(range(NSEED))
    rows = []
    for dsn in cm.DATASETS:
        want_cost = dsn in ("dbpedia", "20ng")
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, L, meta, n = c["P"], c["L"], c["meta"], c["n"]
            Xn = normalize(P, "l2")
            rng = np.random.default_rng(cm.SEED)
            a, b = cm.shared_pairs(n, rng)                 # ONE fixed pair sample
            cos = np.sum(P[a] * P[b], axis=1)
            gold = cm.gdist_vec(L, a, b)
            # canonical (cached seed-42 tree) reference on the same pairs
            rho_canon = cm.partial_spearman(c["cophM"][c["lab"][a], c["lab"][b]], cos, gold)

            rhos, costs = [], []
            for s in seeds:
                rho, wc = tree_rho_and_cost(Xn, P, a, b, cos, gold, L, meta, s, want_cost)
                rhos.append(rho)
                if wc is not None:
                    costs.append(wc)
                print(f"E10 {dsn}/{enc} seed={s}: rho={rho:.4f}"
                      + (f" wardcost={wc:.4f}" if wc is not None else ""), flush=True)
            rhos = np.array(rhos)
            r = dict(dataset=dsn, encoder=enc, nseed=NSEED,
                     rho_canonical_seed42=round(float(rho_canon), 4),
                     rho_mean=round(float(rhos.mean()), 4), rho_sd=round(float(rhos.std(ddof=1)), 4),
                     rho_min=round(float(rhos.min()), 4), rho_max=round(float(rhos.max()), 4),
                     rho_ci=[round(float(np.percentile(rhos, 2.5)), 4),
                             round(float(np.percentile(rhos, 97.5)), 4)],
                     rho_all=[round(float(x), 4) for x in rhos])
            if costs:
                costs = np.array(costs)
                r.update(wardcost_mean=round(float(costs.mean()), 4),
                         wardcost_sd=round(float(costs.std(ddof=1)), 4),
                         wardcost_min=round(float(costs.min()), 4),
                         wardcost_max=round(float(costs.max()), 4),
                         wardcost_all=[round(float(x), 4) for x in costs])
            rows.append(r)
            print(f"E10 {dsn}/{enc}: rho {r['rho_mean']}+-{r['rho_sd']} "
                  f"[{r['rho_min']},{r['rho_max']}] (canon {r['rho_canonical_seed42']})", flush=True)

    cm.write_json("e10_tree_seed", dict(experiment="E10_tree_seed_variability", nseed=NSEED, cells=rows))
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Enc. & $\rho$ mean$\pm$SD & $\rho$ min--max & canon \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset']} & {r['encoder']} & {r['rho_mean']:.3f}$\\pm${r['rho_sd']:.3f} & "
                     f"{r['rho_min']:.3f}--{r['rho_max']:.3f} & {r['rho_canonical_seed42']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e10_tree_seed", "\n".join(lines))
    print("E10 done.")


if __name__ == "__main__":
    main()
