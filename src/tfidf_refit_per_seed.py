"""TF-IDF refit - neural-minus-TF-IDF relational gap, paired per seed.

E2 compares the neural and TF-IDF trees on one seed. This repeats the NSEED=20 refit protocol (the
E10 refits) for the TF-IDF trees and pairs each neural refit against the TF-IDF refit of the SAME
seed to produce a per-seed Delta = rho_neural - rho_tfidf, showing the neural>TF-IDF relational gap
is not a property of one lucky tree pair. The neural arm refits with the identical seeds / fixed pair
sample used by E10, so its per-seed rho must reproduce E10 exactly; we load e10_tree_seed.json if
present and report the max abs diff as a built-in reproducibility cross-check. Per dataset the TF-IDF
projected space (TF-IDF->SVD->L2->PCA@36%) is built once (seed-invariant); only the k-means seed
varies. Needs the raw texts. Output: json/tfidf_refit_per_seed.json
"""

# Pin BLAS / OpenMP to a single thread BEFORE numpy is imported, for reproducible k-means and
# to avoid a native OpenBLAS thread-metadata crash in the SVD path on many-core machines.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import os
import json
import numpy as np
from sklearn.preprocessing import normalize
from sklearn.cluster import KMeans

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm
import weighted_ward as ww

NSEED = 3 if cm.FAST else 20


def refit(Xn, seed):
    km = KMeans(cm.K, random_state=seed, n_init=(2 if cm.FAST else 3)).fit(Xn)
    sizes = np.bincount(km.labels_, minlength=cm.K).astype(float)
    Zw = ww.build(km.cluster_centers_, sizes)
    return km.labels_, cm.cophM_from(Zw, km.cluster_centers_)


def rho_series(M, a, b, cos, gold):
    Xn = normalize(M, "l2")
    out = []
    for s in range(NSEED):
        labs, cophM_s = refit(Xn, s)
        out.append(float(cm.partial_spearman(cophM_s[labs[a], labs[b]], cos, gold)))
    return out


def load_c10():
    p = os.path.join(cm.JSONDIR, "e10_tree_seed.json")
    if not os.path.exists(p):
        return {}
    d = json.load(open(p, encoding="utf-8"))
    return {(c["dataset"], c["encoder"]): c.get("rho_all", []) for c in d.get("cells", [])}


def main():
    c10 = load_c10()
    rows = []
    for dsn in cm.DATASETS:
        base = cm.load_cell(dsn, "SBERT")
        L, n = base["L"], base["n"]
        a, b = cm.shared_pairs(n, np.random.default_rng(cm.SEED))   # EXACT E10 pair sample
        gold = cm.gdist_vec(L, a, b)

        # TF-IDF arm: projected space built once; refit tree per seed
        try:
            tfs = cm.tfidf_space(cm.load_texts(dsn))
        except Exception as e:
            print(f"[tfidf_refit] {dsn}: SKIPPED (texts unavailable: {e})", flush=True)
            continue
        XnT = normalize(tfs, "l2")
        cosT = np.sum(XnT[a] * XnT[b], axis=1)
        rhoT_all = rho_series(tfs, a, b, cosT, gold)
        print(f"[tfidfrefit] {dsn} TF-IDF rho_all mean={np.mean(rhoT_all):.4f}", flush=True)

        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P = c["P"]
            cosN = np.sum(P[a] * P[b], axis=1)
            rhoN_all = rho_series(P, a, b, cosN, gold)
            delta = np.array(rhoN_all) - np.array(rhoT_all)
            # E10 reproducibility cross-check
            e10 = c10.get((dsn, enc), [])
            maxdiff = (round(float(np.max(np.abs(np.array(rhoN_all) - np.array(e10)))), 5)
                       if len(e10) == len(rhoN_all) and len(e10) else None)
            r = dict(dataset=dsn, encoder=enc, nseed=NSEED,
                     rho_neural_all=[round(x, 4) for x in rhoN_all],
                     rho_tfidf_all=[round(x, 4) for x in rhoT_all],
                     delta_all=[round(float(x), 4) for x in delta],
                     delta_mean=round(float(delta.mean()), 4),
                     delta_sd=round(float(delta.std(ddof=1)), 4),
                     delta_min=round(float(delta.min()), 4),
                     delta_max=round(float(delta.max()), 4),
                     delta_ci=[round(float(np.percentile(delta, 2.5)), 4),
                               round(float(np.percentile(delta, 97.5)), 4)],
                     share_delta_above_zero=round(float(np.mean(delta > 0)), 4),
                     n_delta_above_zero=int(np.sum(delta > 0)),
                     neural_vs_E10_maxabsdiff=maxdiff)
            rows.append(r)
            print(f"[tfidfrefit] {dsn}/{enc}: delta {r['delta_mean']}+-{r['delta_sd']} "
                  f"[{r['delta_min']},{r['delta_max']}] share>0={r['share_delta_above_zero']} "
                  f"E10-maxdiff={maxdiff}", flush=True)

    cm.write_json("tfidf_refit_per_seed", dict(experiment="tfidf_refits_neural_minus_tfidf_per_seed",
                                        nseed=NSEED, cells=rows))
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Dataset & Enc. & $\Delta$ mean$\pm$SD & $\Delta$ min--max & share $>0$ & vs E10 \\", r"\midrule"]
    for r in rows:
        vs = "-" if r["neural_vs_E10_maxabsdiff"] is None else f"{r['neural_vs_E10_maxabsdiff']:.0e}"
        lines.append(f"{r['dataset']} & {r['encoder']} & "
                     f"{r['delta_mean']:.3f}$\\pm${r['delta_sd']:.3f} & "
                     f"{r['delta_min']:.3f}--{r['delta_max']:.3f} & "
                     f"{r['share_delta_above_zero']:.2f} & {vs} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("tfidf_refit_per_seed", "\n".join(lines))
    print("[tfidfrefit] done.")


if __name__ == "__main__":
    main()
