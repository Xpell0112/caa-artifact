"""E7 - 20 Newsgroups under an alternative coarse grouping.

The default coarse 20NG labels are the prefix before the first '.', which splits religion across
top-level nodes (alt.atheism -> 'alt', soc.religion.christian -> 'soc', talk.religion.misc ->
'talk'). We test robustness to a well-motivated alternative grouping that unifies religion and
separates politics:
  comp.* -> comp | rec.* -> rec | sci.* -> sci | misc.forsale -> forsale |
  talk.politics.* -> politics | {alt.atheism, soc.religion.christian, talk.religion.misc} -> religion
We recompute the partial rho (tree|cos, with document-blocked CI) and the coarse-level AMI under both
groupings for 20NG SBERT and LaBSE. Stability across groupings means the finding does not hinge on
the labelling choice. Deterministic (seed 42). Output: json/e7_20ng_altgrouping.json, tex/...tex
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

ALT = {}
for ng in ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware",
           "comp.sys.mac.hardware", "comp.windows.x"]:
    ALT[ng] = "comp"
for ng in ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"]:
    ALT[ng] = "rec"
for ng in ["sci.crypt", "sci.electronics", "sci.med", "sci.space"]:
    ALT[ng] = "sci"
ALT["misc.forsale"] = "forsale"
for ng in ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"]:
    ALT[ng] = "politics"
for ng in ["alt.atheism", "soc.religion.christian", "talk.religion.misc"]:
    ALT[ng] = "religion"


def main():
    rows = []
    for enc in cm.ENCS:
        c = cm.load_cell("20ng", enc)
        P, lab, Zw, cophM, meta, n = c["P"], c["lab"], c["Zw"], c["cophM"], c["meta"], c["n"]
        leaf = np.asarray(meta["gold"]["leaf"])
        parent = np.asarray(meta["gold"]["parent"])
        assert set(leaf.tolist()) <= set(ALT), "unexpected leaf labels"
        alt = np.array([ALT[x] for x in leaf])
        rng = np.random.default_rng(cm.SEED)
        a, b = cm.shared_pairs(n, rng)
        cos = np.sum(P[a] * P[b], axis=1)
        for name, coarse in [("prefix(7)", parent), ("alt-religion(6)", alt)]:
            L = [coarse, leaf]
            gold = cm.gdist_vec(L, a, b)
            rho = cm.partial_spearman(cophM[lab[a], lab[b]], cos, gold)
            lo, hi, _ = cm.doc_blocked_ci(cophM, lab, P, L, n, np.random.default_rng(cm.SEED + 13))
            k = len(set(coarse.tolist()))
            tree_ami = AMI(coarse, fcluster(Zw, t=k, criterion="maxclust")[lab])
            flat_ami = AMI(coarse, KMeans(k, random_state=cm.SEED, n_init=5).fit_predict(P))
            r = dict(encoder=enc, grouping=name, n_coarse=int(k), rho=round(float(rho), 4),
                     ci=[round(lo, 4), round(hi, 4)], ci_excludes_0=bool(lo > 0),
                     coarse_tree_ami=round(float(tree_ami), 4), coarse_flat_ami=round(float(flat_ami), 4))
            rows.append(r)
            print(f"E7 20ng/{enc}/{name}: rho={rho:.4f} CI[{lo:.4f},{hi:.4f}] "
                  f"treeAMI={tree_ami:.3f} flatAMI={flat_ami:.3f}", flush=True)
    cm.write_json("e7_20ng_altgrouping", dict(experiment="E7", alt_map=ALT, cells=rows))
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"Enc. & Grouping & $\rho$ [95\% CI] & tree AMI & flat AMI \\", r"\midrule"]
    for r in rows:
        lines.append(f"{r['encoder']} & {r['grouping']} & {r['rho']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] & "
                     f"{r['coarse_tree_ami']:.3f} & {r['coarse_flat_ami']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e7_20ng_altgrouping", "\n".join(lines))
    print("E7 done.")


if __name__ == "__main__":
    main()
