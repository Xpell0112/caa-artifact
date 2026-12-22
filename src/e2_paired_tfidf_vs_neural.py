"""E2 - Paired comparison of the TF-IDF tree against the SBERT and LaBSE trees.

The relational test gives a separate number for the neural tree and for a lexical (TF-IDF) tree, but
a separate number for each is not a paired test of their difference. Here, on the SAME item universe,
the SAME sampled pairs, and the SAME gold-path metric, we compute the neural rho, the TF-IDF rho, and
their PAIRED difference (delta = neural - TF-IDF) with a document-blocked bootstrap CI (resample
items, regenerate pairs, recompute both rho on the same resample). A CI that includes 0 means the two
representations are statistically indistinguishable on that dataset. Deterministic (seed 42). Needs
the raw texts for the TF-IDF tree. Output: json/e2_paired_tfidf_vs_neural.json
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
        # TF-IDF tree (shared across encoders; same item order as d4cache)
        try:
            tfs = cm.tfidf_space(cm.load_texts(dsn))
            labT, centT, ZwT, cophMT, XnT = cm.weighted_pipeline(tfs)
        except Exception as e:
            rows.append(dict(dataset=dsn, error=str(e)[:200]))
            print(f"E2 {dsn}: DEFERRED ({e})", flush=True)
            continue
        base = cm.load_cell(dsn, "SBERT")
        L, n = base["L"], base["n"]
        assert len(XnT) == n, f"tfidf/item mismatch {dsn}"
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            P, lab, cophM = c["P"], c["lab"], c["cophM"]
            rng = np.random.default_rng(cm.SEED)
            a, b = cm.shared_pairs(n, rng)
            gold = cm.gdist_vec(L, a, b)
            cosN = np.sum(P[a] * P[b], axis=1)
            cosT = np.sum(XnT[a] * XnT[b], axis=1)
            rhoN = cm.partial_spearman(cophM[lab[a], lab[b]], cosN, gold)
            rhoT = cm.partial_spearman(cophMT[labT[a], labT[b]], cosT, gold)
            # paired document-blocked bootstrap of the difference
            boot = np.empty(cm.NBOOT)
            br = np.random.default_rng(cm.SEED + 21)
            for i in range(cm.NBOOT):
                items = br.integers(0, n, n)
                ia = items[br.integers(0, n, cm.NPAIR)]; ib = items[br.integers(0, n, cm.NPAIR)]
                mk = ia != ib; ia, ib = ia[mk], ib[mk]
                gd = cm.gdist_vec(L, ia, ib)
                rn = cm.partial_spearman(cophM[lab[ia], lab[ib]], np.sum(P[ia] * P[ib], axis=1), gd)
                rt = cm.partial_spearman(cophMT[labT[ia], labT[ib]], np.sum(XnT[ia] * XnT[ib], axis=1), gd)
                boot[i] = rn - rt
            lo, hi = np.percentile(boot, [2.5, 97.5])
            r = dict(dataset=dsn, encoder=enc, rho_neural=round(float(rhoN), 4), rho_tfidf=round(float(rhoT), 4),
                     delta_neural_minus_tfidf=round(float(rhoN - rhoT), 4),
                     delta_ci=[round(float(lo), 4), round(float(hi), 4)],
                     indistinguishable=bool(lo <= 0 <= hi))
            rows.append(r)
            print(f"E2 {dsn}/{enc} vs TF-IDF: neural={rhoN:.4f} tfidf={rhoT:.4f} "
                  f"delta={rhoN-rhoT:+.4f} CI[{lo:+.4f},{hi:+.4f}] indist={r['indistinguishable']}", flush=True)
    cm.write_json("e2_paired_tfidf_vs_neural", dict(experiment="E2", cells=rows))
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Enc. & neural $\rho$ & TF-IDF $\rho$ & $\Delta$ [95\% CI] \\", r"\midrule"]
    for r in rows:
        if "error" in r:
            continue
        lines.append(f"{r['dataset']} & {r['encoder']} & {r['rho_neural']:.3f} & {r['rho_tfidf']:.3f} & "
                     f"{r['delta_neural_minus_tfidf']:+.3f} [{r['delta_ci'][0]:+.3f},{r['delta_ci'][1]:+.3f}] \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e2_paired_tfidf_vs_neural", "\n".join(lines))
    print("E2 done.")


if __name__ == "__main__":
    main()
