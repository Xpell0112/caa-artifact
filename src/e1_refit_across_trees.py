"""E1 refit - the strong-predictor residual across the E10 refit trees.

Is the embedding-residual that E1 finds (the alignment the tree adds over the strong predictor) a
property of the one seed-42 tree, or does it survive reseeding? For each of the six cells we train
the strong embedding->gold predictor ONCE on the document-blocked TRAIN pairs (identical to E1), then
recompute the partial Spearman rho(gold, cophenetic | strong) on the fixed document-blocked TEST
pairs for EACH of NSEED=20 refit trees (refit k-means seed -> size-weighted Ward). The predictor is
frozen; only the tree varies. Records per cell: rho across seeds, mean, SD, min/max, 95% range, the
share of seeds with rho>0, and the cached seed-42 value as a reference. If the share above zero is
1.0 and the mean stays clearly positive, the tree's unique residual survives reseeding.
Output: json/e1_refit_across_trees.json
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
from sklearn.ensemble import HistGradientBoostingRegressor

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import weighted_ward as ww

NSEED = 3 if cm.FAST else 20
TEST_FRAC = 0.30
N_TRAIN = 4000 if cm.FAST else 80000
N_TEST = 2000 if cm.FAST else 40000


def feats(P, a, b):
    diff = np.abs(P[a] - P[b]); prod = P[a] * P[b]
    cos = np.sum(P[a] * P[b], axis=1, keepdims=True)
    l2 = np.sqrt(np.sum((P[a] - P[b]) ** 2, axis=1, keepdims=True))
    return np.hstack([diff, prod, cos, l2])


def sample_within(items, n_pairs, rng):
    a = items[rng.integers(0, len(items), n_pairs)]
    b = items[rng.integers(0, len(items), n_pairs)]
    ok = a != b
    return a[ok], b[ok]


def refit_cophM(Xn, seed):
    km = KMeans(cm.K, random_state=seed, n_init=(2 if cm.FAST else 3)).fit(Xn)
    sizes = np.bincount(km.labels_, minlength=cm.K).astype(float)
    Zw = ww.build(km.cluster_centers_, sizes)
    return km.labels_, cm.cophM_from(Zw, km.cluster_centers_)


def main():
    rows = []
    for dsn in cm.DATASETS:
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, lab, cophM, L, n = c["P"], c["lab"], c["cophM"], c["L"], c["n"]
            rng = np.random.default_rng(cm.SEED)
            perm = rng.permutation(n)
            n_test = int(TEST_FRAC * n)
            test_items, train_items = perm[:n_test], perm[n_test:]
            ta, tb = sample_within(train_items, N_TRAIN, rng)
            ea, eb = sample_within(test_items, N_TEST, rng)
            g_tr = cm.gdist_vec(L, ta, tb)
            g_te = cm.gdist_vec(L, ea, eb)

            strong = HistGradientBoostingRegressor(random_state=cm.SEED, max_iter=300, learning_rate=0.08)
            strong.fit(feats(P, ta, tb), g_tr)
            pred = strong.predict(feats(P, ea, eb))

            # canonical cached seed-42 tree, same test pairs + same predictor
            rho_canon = cm.partial_spearman(cophM[lab[ea], lab[eb]], pred, g_te)

            Xn = normalize(P, "l2")
            rhos = []
            for s in range(NSEED):
                labs, cophM_s = refit_cophM(Xn, s)
                coph_te = cophM_s[labs[ea], labs[eb]]
                rho = cm.partial_spearman(coph_te, pred, g_te)
                rhos.append(float(rho))
                print(f"[e1refit] {dsn}/{enc} seed={s}: partial_rho(tree|strong)={rho:.4f}", flush=True)
            rhos = np.array(rhos)
            r = dict(dataset=dsn, encoder=enc, nseed=NSEED,
                     partial_rho_canonical_seed42=round(float(rho_canon), 4),
                     partial_rho_mean=round(float(rhos.mean()), 4),
                     partial_rho_sd=round(float(rhos.std(ddof=1)), 4),
                     partial_rho_min=round(float(rhos.min()), 4),
                     partial_rho_max=round(float(rhos.max()), 4),
                     partial_rho_ci=[round(float(np.percentile(rhos, 2.5)), 4),
                                     round(float(np.percentile(rhos, 97.5)), 4)],
                     share_seeds_above_zero=round(float(np.mean(rhos > 0)), 4),
                     n_seeds_above_zero=int(np.sum(rhos > 0)),
                     partial_rho_all=[round(float(x), 4) for x in rhos])
            rows.append(r)
            print(f"[e1refit] {dsn}/{enc}: mean {r['partial_rho_mean']}+-{r['partial_rho_sd']} "
                  f"[{r['partial_rho_min']},{r['partial_rho_max']}] share>0={r['share_seeds_above_zero']} "
                  f"(canon {r['partial_rho_canonical_seed42']})", flush=True)

    cm.write_json("e1_refit_across_trees", dict(experiment="E1_partial_rho_across_refit_trees",
                                     nseed=NSEED, cells=rows))
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Dataset & Enc. & partial $\rho$ mean$\pm$SD & min--max & share $>0$ & canon \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['dataset']} & {r['encoder']} & "
                     f"{r['partial_rho_mean']:.3f}$\\pm${r['partial_rho_sd']:.3f} & "
                     f"{r['partial_rho_min']:.3f}--{r['partial_rho_max']:.3f} & "
                     f"{r['share_seeds_above_zero']:.2f} & {r['partial_rho_canonical_seed42']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e1_refit_across_trees", "\n".join(lines))
    print("[e1refit] done.")


if __name__ == "__main__":
    main()
