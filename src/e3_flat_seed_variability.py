"""E3 - Seed-to-seed variability of the flat k-means baseline (the cut-cost noise floor).

A single flat k-means fit is a noisy reference: its cut cost and its AMI move with the random seed.
To read each Ward-vs-flat gap against that noise, we refit flat k-means with NSEED=30 seeds and
report the flat cut-cost band and the flat-AMI band at each gold level. The Ward cut is fixed (one
weighted tree). Deterministic. Output: json/e3_flat_seed_variability.json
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

NSEED = 5 if cm.FAST else 30
NINIT = 1 if cm.FAST else 3


def main():
    rows = []
    for dsn in cm.DATASETS:
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, lab, Zw, L, meta = c["P"], c["lab"], c["Zw"], c["L"], c["meta"]
            cost, nk = cm._cost_fn(L, meta)
            ward_cost = cost(fcluster(Zw, t=nk, criterion="maxclust")[lab])
            flat_costs = []
            for s in range(NSEED):
                flat_costs.append(cost(KMeans(nk, random_state=s, n_init=NINIT).fit_predict(P)))
            flat_costs = np.array(flat_costs)
            lo, hi = np.percentile(flat_costs, [2.5, 97.5])
            ward_pct_band = [round(100 * (ward_cost - hi) / flat_costs.mean(), 2),
                             round(100 * (ward_cost - lo) / flat_costs.mean(), 2)]
            # flat-AMI band + fixed tree-AMI per gold level
            levels = []
            for lv in meta["levels"]:
                g = np.asarray(meta["gold"][lv]); k = len(set(g.tolist()))
                tree_ami = AMI(g, fcluster(Zw, t=k, criterion="maxclust")[lab])
                amis = np.array([AMI(g, KMeans(k, random_state=s, n_init=NINIT).fit_predict(P)) for s in range(NSEED)])
                alo, ahi = np.percentile(amis, [2.5, 97.5])
                levels.append(dict(resolution=lv, k=int(k), tree_ami=round(float(tree_ami), 4),
                                   flat_ami_mean=round(float(amis.mean()), 4), flat_ami_sd=round(float(amis.std()), 4),
                                   flat_ami_ci=[round(float(alo), 4), round(float(ahi), 4)],
                                   tree_above_flat_band=bool(tree_ami > ahi), tree_below_flat_band=bool(tree_ami < alo)))
            r = dict(dataset=dsn, encoder=enc, k_fine=int(nk), nseed=NSEED,
                     ward_cost=round(float(ward_cost), 4),
                     flat_cost_mean=round(float(flat_costs.mean()), 4), flat_cost_sd=round(float(flat_costs.std()), 4),
                     flat_cost_ci=[round(float(lo), 4), round(float(hi), 4)],
                     ward_inside_flat_band=bool(lo <= ward_cost <= hi),
                     ward_pct_vs_flatband=ward_pct_band, levels=levels)
            rows.append(r)
            print(f"E3 {dsn}/{enc}: ward={ward_cost:.3f} flat band[{lo:.3f},{hi:.3f}] "
                  f"(mean {flat_costs.mean():.3f}+-{flat_costs.std():.3f}) ward_in_band={r['ward_inside_flat_band']}", flush=True)
    cm.write_json("e3_flat_seed_variability", dict(experiment="E3", nseed=NSEED, cells=rows))
    print("E3 done.")


if __name__ == "__main__":
    main()
