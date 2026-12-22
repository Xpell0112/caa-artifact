"""E1 - Embedding-only predictor baselines, with document-blocked intervals.

A reader might object that a flexible embedding-only predictor, evaluated with document-level
separation, could recover the same gold-label information the tree carries without any tree at all.
To test this directly we:
  (1) train a strong predictor (gradient-boosted regression, HistGBM) and a deliberately simpler
      one (a linear model on cosine and a few interaction terms) to map an embedding pair to its
      gold-path distance -- two predictors of different strength;
  (2) report the partial Spearman rho(gold, cophenetic | predictor) for all six settings with
      DOCUMENT-BLOCKED 95% bootstrap intervals (resample test documents, regenerate test pairs,
      re-predict, recompute), so a positive residual means the tree adds alignment the predictor
      itself does not supply;
  (3) keep the DBpedia Delta-R^2 regression with the strong predictor as the baseline;
  (4) apply the same recipe to a TF-IDF tree for symmetry (best-effort; needs the raw texts).

Document-blocked split (seed 42): each item is a document; 30% test items, 70% train items; train
pairs are drawn within train items and test pairs within test items, so the two share no document.
For a pair, the predictor inputs are the element-wise difference and element-wise product of the two
embeddings together with their cosine and Euclidean distance. Deterministic. Pure sklearn on the
cached projected embeddings. Output: json/e1_embedding_only.json, tex/e1_*.tex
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm

N_TRAIN = 4000 if cm.FAST else 80000
N_TEST = 2000 if cm.FAST else 40000
TEST_FRAC = 0.30
NBOOT = cm.NBOOT


def feats(P, a, b):
    diff = np.abs(P[a] - P[b])
    prod = P[a] * P[b]
    cos = np.sum(P[a] * P[b], axis=1, keepdims=True)
    l2 = np.sqrt(np.sum((P[a] - P[b]) ** 2, axis=1, keepdims=True))
    return np.hstack([diff, prod, cos, l2])


def simple_feats(P, a, b):
    cos = np.sum(P[a] * P[b], axis=1)
    l2 = np.sqrt(np.sum((P[a] - P[b]) ** 2, axis=1))
    return np.column_stack([cos, cos ** 2, l2, cos * l2])


def sample_within(items, n_pairs, rng):
    a = items[rng.integers(0, len(items), n_pairs)]
    b = items[rng.integers(0, len(items), n_pairs)]
    ok = a != b
    return a[ok], b[ok]


def r2(y, X):
    X = np.column_stack([np.ones(len(y)), X])
    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def run_cell(dsn, enc, P, lab, cophM, L):
    n = len(P)
    rng = np.random.default_rng(cm.SEED)
    perm = rng.permutation(n)
    n_test = int(TEST_FRAC * n)
    test_items, train_items = perm[:n_test], perm[n_test:]
    ta, tb = sample_within(train_items, N_TRAIN, rng)
    ea, eb = sample_within(test_items, N_TEST, rng)
    g_tr = cm.gdist_vec(L, ta, tb)
    g_te = cm.gdist_vec(L, ea, eb)
    cos_te = np.sum(P[ea] * P[eb], axis=1)
    coph_te = cophM[lab[ea], lab[eb]]

    strong = HistGradientBoostingRegressor(random_state=cm.SEED, max_iter=300, learning_rate=0.08)
    strong.fit(feats(P, ta, tb), g_tr)
    pred_strong = strong.predict(feats(P, ea, eb))
    simple = LinearRegression().fit(simple_feats(P, ta, tb), g_tr)
    pred_simple = simple.predict(simple_feats(P, ea, eb))

    part_cos = cm.partial_spearman(coph_te, cos_te, g_te)
    part_strong = cm.partial_spearman(coph_te, pred_strong, g_te)
    part_simple = cm.partial_spearman(coph_te, pred_simple, g_te)

    # document-blocked bootstrap of each partial (resample test items, re-draw pairs, re-predict)
    bcos, bstr, bsim = [], [], []
    for _ in range(NBOOT):
        items = test_items[rng.integers(0, len(test_items), len(test_items))]
        ba, bb = sample_within(items, N_TEST, rng)
        gg = cm.gdist_vec(L, ba, bb)
        cc = np.sum(P[ba] * P[bb], axis=1)
        cph = cophM[lab[ba], lab[bb]]
        bcos.append(cm.partial_spearman(cph, cc, gg))
        bstr.append(cm.partial_spearman(cph, strong.predict(feats(P, ba, bb)), gg))
        bsim.append(cm.partial_spearman(cph, simple.predict(simple_feats(P, ba, bb)), gg))

    def ci(arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return round(float(lo), 4), round(float(hi), 4)

    cl, ch = ci(bcos); sl, sh = ci(bstr); il, ih = ci(bsim)
    out = dict(
        dataset=dsn, encoder=enc, n_items=n, n_test_items=int(len(test_items)), n_test_pairs=int(len(ea)),
        spearman_cos_vs_gold=round(cm.spearman(cos_te, g_te), 4),
        spearman_tree_vs_gold=round(cm.spearman(coph_te, g_te), 4),
        spearman_strongpred_vs_gold=round(cm.spearman(pred_strong, g_te), 4),
        spearman_simplepred_vs_gold=round(cm.spearman(pred_simple, g_te), 4),
        partial_tree_given_cos=round(part_cos, 4), partial_tree_given_cos_ci=[cl, ch],
        partial_tree_given_strong=round(part_strong, 4), partial_tree_given_strong_ci=[sl, sh],
        partial_tree_given_simple=round(part_simple, 4), partial_tree_given_simple_ci=[il, ih],
        strong_ci_excludes_0=bool(sl > 0 or sh < 0),
    )
    # Delta-R^2 (DBpedia both encoders): add cophenetic on top of the STRONG predictor
    if dsn == "dbpedia":
        base = r2(g_te, pred_strong.reshape(-1, 1))
        full = r2(g_te, np.column_stack([pred_strong, coph_te]))
        base_cos = r2(g_te, cos_te.reshape(-1, 1))
        full_cos = r2(g_te, np.column_stack([cos_te, coph_te]))
        out["dR2_coph_over_strong"] = round(full - base, 4)
        out["dR2_coph_over_cos"] = round(full_cos - base_cos, 4)
    return out


def run_tfidf_arm(dsn, L_shared_meta):
    """Symmetry with Table 2: build the TF-IDF tree + an embedding-only predictor in TF-IDF space."""
    texts = cm.load_texts(dsn)
    space = cm.tfidf_space(texts)
    lab, cent, Zw, cophM, Xn = cm.weighted_pipeline(space)
    # gold from the shared cached meta of this dataset (same item order/universe as d4cache SBERT)
    L = cm.gold_levels(L_shared_meta)
    assert len(Xn) == len(L[0]), f"tfidf/item mismatch {dsn}: {len(Xn)} vs {len(L[0])}"
    n = len(Xn)
    rng = np.random.default_rng(cm.SEED)
    perm = rng.permutation(n)
    n_test = int(TEST_FRAC * n)
    test_items, train_items = perm[:n_test], perm[n_test:]
    ta, tb = sample_within(train_items, N_TRAIN, rng)
    ea, eb = sample_within(test_items, N_TEST, rng)
    g_tr = cm.gdist_vec(L, ta, tb)
    g_te = cm.gdist_vec(L, ea, eb)
    cos_te = np.sum(Xn[ea] * Xn[eb], axis=1)
    coph_te = cophM[lab[ea], lab[eb]]
    strong = HistGradientBoostingRegressor(random_state=cm.SEED, max_iter=300, learning_rate=0.08)
    strong.fit(feats(Xn, ta, tb), g_tr)
    pred = strong.predict(feats(Xn, ea, eb))
    return dict(dataset=dsn, representation="TF-IDF", n_items=n,
                partial_tfidftree_given_cos=round(cm.partial_spearman(coph_te, cos_te, g_te), 4),
                partial_tfidftree_given_strong=round(cm.partial_spearman(coph_te, pred, g_te), 4))


def main():
    cells = []
    for dsn in cm.DATASETS:
        meta = None
        for enc in cm.ENCS:
            c = cm.load_cell(dsn, enc)
            meta = c["meta"]
            r = run_cell(dsn, enc, c["P"], c["lab"], c["cophM"], c["L"])
            cells.append(r)
            print(f"E1 {dsn}/{enc}: tree|cos={r['partial_tree_given_cos']:.3f}{r['partial_tree_given_cos_ci']} "
                  f"tree|STRONG={r['partial_tree_given_strong']:.3f}{r['partial_tree_given_strong_ci']} "
                  f"tree|simple={r['partial_tree_given_simple']:.3f}", flush=True)
    tfidf = []
    for dsn in cm.DATASETS:
        try:
            meta = cm.load_cell(dsn, "SBERT")["meta"]
            r = run_tfidf_arm(dsn, meta)
            tfidf.append(r)
            print(f"E1 TF-IDF {dsn}: tfidftree|cos={r['partial_tfidftree_given_cos']:.3f} "
                  f"tfidftree|strong={r['partial_tfidftree_given_strong']:.3f}", flush=True)
        except Exception as e:
            tfidf.append(dict(dataset=dsn, representation="TF-IDF", error=str(e)[:200]))
            print(f"E1 TF-IDF {dsn}: DEFERRED ({e})", flush=True)

    cm.write_json("e1_embedding_only", dict(experiment="E1", neural=cells, tfidf=tfidf,
                                            model="HistGBM(max_iter=300,lr=0.08); simple=LinearReg(cos,cos^2,l2,cos*l2)",
                                            split=f"document-blocked, test_frac={TEST_FRAC}, "
                                                  f"train_pairs={N_TRAIN}, test_pairs={N_TEST}"))
    # LaTeX: main E1 table
    lines = [r"\begin{tabular}{llccc}", r"\toprule",
             r"Dataset & Enc. & tree$\mid$cos & tree$\mid$strong & tree$\mid$simple \\", r"\midrule"]
    for r in cells:
        lines.append(f"{r['dataset']} & {r['encoder']} & "
                     f"{r['partial_tree_given_cos']:.3f} & "
                     f"{r['partial_tree_given_strong']:.3f} [{r['partial_tree_given_strong_ci'][0]:.3f},{r['partial_tree_given_strong_ci'][1]:.3f}] & "
                     f"{r['partial_tree_given_simple']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cm.write_tex("e1_embedding_only", "\n".join(lines))
    print("\nE1 done -> json/e1_embedding_only.json, tex/e1_embedding_only.tex")


if __name__ == "__main__":
    main()
