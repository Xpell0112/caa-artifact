"""Shared, side-effect-free helpers for the control-anchored audit experiments.

Everything here is imported by the experiment scripts and the orchestrator. The core relational
estimator (resid_rank / partial_spearman / gdist_vec) is the single estimator used for every number
in the paper. Nothing in this module runs on import.

Determinism: SEED=42 throughout; each experiment seeds its own np.random.default_rng. Single-thread
BLAS/OpenMP is pinned (below) so k-means is bit-reproducible across runs. FAST mode (env SRW_FAST=1)
shrinks bootstrap / null / pair counts for a quick end-to-end plumbing test; a real run leaves it
unset.
"""
import os

# Pin BLAS / OpenMP to one thread BEFORE sklearn is imported so k-means is
# bit-reproducible across runs (the alternative is small run-to-run drift in flat baselines).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import sys
import json
import time
import hashlib
import platform

import numpy as np
from scipy import stats
from scipy.cluster.hierarchy import cophenet, fcluster
from scipy.spatial.distance import pdist, squareform

# ---------------------------------------------------------------- paths (repo-root relative)
HERE = os.path.dirname(os.path.abspath(__file__))              # <repo>/src
ROOT = os.path.dirname(HERE)                                   # <repo>
DATA = os.path.join(ROOT, "data")
CACHE = os.path.join(DATA, "cache")                            # projected-embedding cache (shipped)
TEXTS = os.path.join(DATA, "texts")                            # raw text samples for the TF-IDF control
REF = os.path.join(DATA, "reference")                          # reference CSVs for the reproduction check
OUT = os.path.join(ROOT, "outputs")                            # everything is written here
JSONDIR = os.path.join(OUT, "json")
TEXDIR = os.path.join(OUT, "tex")
FIGDIR = os.path.join(OUT, "figs")
LOGDIR = os.path.join(OUT, "logs")
# internal aliases kept so the helpers below read unchanged
D4 = CACHE
EXTERNAL = TEXTS
OUTDIR = OUT
sys.path.insert(0, HERE)
import weighted_ward as ww  # noqa: E402

for _d in (JSONDIR, TEXDIR, FIGDIR, LOGDIR, os.path.join(OUT, "phase0")):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------- config
FAST = os.environ.get("SRW_FAST", "") == "1"
SEED = 42
NPAIR = 2000 if FAST else 40000
NBOOT = 50 if FAST else 1000
NULL = 20 if FAST else 100
NULL_BIG = 50 if FAST else 1000          # E5
K = 300
DATASETS = ["dbpedia", "wos", "20ng"]
ENCS = ["SBERT", "LaBSE"]

# ---------------------------------------------------------------- estimator (single estimator, used everywhere)
def resid_rank(v, x):
    xr = stats.rankdata(x).reshape(-1, 1)
    Xb = np.column_stack([np.ones(len(v)), xr])
    c, _, _, _ = np.linalg.lstsq(Xb, stats.rankdata(v), rcond=None)
    return stats.rankdata(v) - Xb @ c


def partial_spearman(coph, cos, gold):
    return float(stats.pearsonr(resid_rank(coph, cos), resid_rank(gold, cos))[0])


def spearman(x, y):
    return float(stats.spearmanr(x, y).correlation)


def gdist_vec(L, a, b):
    """gold-path distance: 2 * (#levels - #matching levels) for nested taxonomies."""
    matches = np.zeros(len(a), dtype=float)
    for lv in L:
        matches += (lv[a] == lv[b])
    return 2.0 * (len(L) - matches)


def gold_levels(meta):
    return [np.asarray(meta["gold"][lv]) for lv in meta["levels"]]


# ---------------------------------------------------------------- d4cache loading
def load_cell(dsn, enc):
    tag = f"{dsn}_{enc}"
    P = np.load(f"{D4}/{tag}_P.npy")
    lab = np.load(f"{D4}/{tag}_labels.npy")
    cent = np.load(f"{D4}/{tag}_centroids.npy")
    Zw = np.load(f"{D4}/{tag}_Zw.npy")
    meta = json.load(open(f"{D4}/{tag}_gold.json", encoding="utf-8"))
    L = gold_levels(meta)
    cophM = squareform(cophenet(Zw, pdist(cent))[1])
    return dict(tag=tag, P=P, lab=lab, cent=cent, Zw=Zw, meta=meta, L=L, cophM=cophM, n=len(P))


def shared_pairs(n, rng, npair=None):
    npair = NPAIR if npair is None else npair
    a = rng.integers(0, n, npair)
    b = rng.integers(0, n, npair)
    ok = a != b
    return a[ok], b[ok]


def cophM_from(Z, cent):
    return squareform(cophenet(Z, pdist(cent))[1])


# ---------------------------------------------------------------- relational rho with CI / null
def rho_point(cophM, lab, P, a, b, gold):
    cos = np.sum(P[a] * P[b], axis=1)
    coph = cophM[lab[a], lab[b]]
    return partial_spearman(coph, cos, gold), cos, coph


def doc_blocked_ci(cophM, lab, P, L, n, rng, nboot=None, npair=None):
    """A1-style document-blocked bootstrap of the partial rho. Returns (lo, hi, boot array)."""
    nboot = NBOOT if nboot is None else nboot
    npair = NPAIR if npair is None else npair
    boot = []
    for _ in range(nboot):
        items = rng.integers(0, n, n)
        ia = items[rng.integers(0, n, npair)]
        ib = items[rng.integers(0, n, npair)]
        mk = ia != ib
        ia, ib = ia[mk], ib[mk]
        cs = np.sum(P[ia] * P[ib], axis=1)
        cp = cophM[lab[ia], lab[ib]]
        gd = gdist_vec(L, ia, ib)
        boot.append(partial_spearman(cp, cs, gd))
    boot = np.array(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi), boot


def null_z(cophM, lab, cos, gold, a, b, rng, nperm=None):
    """Shuffled-leaf null: permute base-cluster positions, keep tree shape. Returns dict."""
    nperm = NULL if nperm is None else nperm
    rho = partial_spearman(cophM[lab[a], lab[b]], cos, gold)
    null = []
    for _ in range(nperm):
        perm = rng.permutation(cophM.shape[0])
        cn = cophM[perm][:, perm][lab[a], lab[b]]
        null.append(partial_spearman(cn, cos, gold))
    null = np.array(null)
    z = (rho - null.mean()) / (null.std() + 1e-9)
    p = float((np.sum(null >= rho) + 1) / (nperm + 1))
    return dict(rho=float(rho), null_mean=float(null.mean()), null_sd=float(null.std()),
                z=float(z), perm_p=p, nperm=int(nperm))


# ---------------------------------------------------------------- cut cost (A3) + AMI (A4)
def _cost_fn(L, meta):
    gfine = L[-1]
    classes = sorted(set(gfine.tolist()))
    nk = len(classes)
    cix = {c: i for i, c in enumerate(classes)}
    path = {c: tuple(lv[np.where(gfine == c)[0][0]] for lv in L) for c in classes}

    def cdist(ca, cb):
        sh = sum(1 for x, y in zip(path[ca], path[cb]) if x == y)
        return 2 * (len(L) - sh)

    from scipy.optimize import linear_sum_assignment

    def cost(pred):
        cm = np.zeros((int(pred.max()) + 1, nk))
        for cl, g in zip(pred, gfine):
            cm[cl, cix[g]] += 1
        ri, ci = linear_sum_assignment(-cm)
        mp = {r: classes[c] for r, c in zip(ri, ci)}
        return float(np.mean([cdist(mp.get(cl, classes[0]), g) for cl, g in zip(pred, gfine)]))

    return cost, nk


def cut_cost(Z, lab, P, L, meta, flat_seed=SEED, flat_ninit=5):
    """Ward(/linkage)-cut cost vs independently-fit flat k-means cost at the fine resolution."""
    cost, nk = _cost_fn(L, meta)
    from sklearn.cluster import KMeans
    induced = fcluster(Z, t=nk, criterion="maxclust")[lab]
    flat = KMeans(nk, random_state=flat_seed, n_init=flat_ninit).fit_predict(P)
    wc, fc = cost(induced), cost(flat)
    return dict(k_fine=nk, ward_cost=round(wc, 4), flat_cost=round(fc, 4),
                difference=round(wc - fc, 4), pct_worse=round(100 * (wc - fc) / fc, 2))


def flat_cost_only(P, L, meta, seed, ninit=3):
    cost, nk = _cost_fn(L, meta)
    from sklearn.cluster import KMeans
    flat = KMeans(nk, random_state=seed, n_init=ninit).fit_predict(P)
    return cost(flat)


# ---------------------------------------------------------------- TF-IDF control representation
def load_texts(dsn):
    if dsn == "dbpedia":
        d = json.load(open(os.path.join(EXTERNAL, "dbpedia_sample.json"), encoding="utf-8"))
        return list(d["text"])
    if dsn == "20ng":
        d = json.load(open(os.path.join(EXTERNAL, "newsgroups_sample.json"), encoding="utf-8"))
        return list(d["text"])
    if dsn == "wos":
        os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
        from datasets import load_dataset
        ds = load_dataset("river-martin/web-of-science-with-label-texts", split="train")
        ab = ds["abstract"]
        rng = np.random.default_rng(SEED)
        wi = rng.choice(len(ab), 30000, replace=False)
        return [ab[i][:400] for i in wi]
    raise ValueError(dsn)


def tfidf_space(texts, seed=SEED):
    """TF-IDF -> SVD(300) -> L2 -> PCA@36% -> truncate (same recipe as the neural pipeline)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.decomposition import TruncatedSVD, PCA
    from sklearn.preprocessing import normalize
    tf = TfidfVectorizer(max_features=50000, min_df=2).fit_transform(texts)
    svd = TruncatedSVD(n_components=300, random_state=seed).fit_transform(tf)
    Xn = normalize(svd, "l2")
    pca = PCA(n_components=min(Xn.shape), random_state=seed).fit(Xn)
    d36 = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.36) + 1)
    return pca.transform(Xn)[:, :d36]


def weighted_pipeline(space, seed=SEED):
    """L2 -> KMeans(300) -> size-weighted Ward. Returns labels, centroids, Zw, cophM, Xn."""
    from sklearn.preprocessing import normalize
    from sklearn.cluster import KMeans
    Xn = normalize(space, "l2")
    km = KMeans(K, random_state=seed, n_init=10).fit(Xn)
    sizes = np.bincount(km.labels_, minlength=K).astype(float)
    Zw = ww.build(km.cluster_centers_, sizes)
    cophM = cophM_from(Zw, km.cluster_centers_)
    return km.labels_, km.cluster_centers_, Zw, cophM, Xn


# ---------------------------------------------------------------- generic Lance-Williams linkage (E6)
def lw_linkage(centroids, sizes, method):
    """Agglomerative linkage over `centroids` (initial Euclidean distances), returned in
    scipy format. method in {'average','complete'}:
      - 'average'  : size-weighted group average (UPGMA; alpha_i = n_i/(n_i+n_j)) -> carries base
                     cluster sizes through merges, the analogue of the size-weighted Ward tree.
      - 'complete' : max-distance (no size notion).
    Unit-tested against scipy in lw_unit_test()."""
    C = np.asarray(centroids, dtype=np.float64)
    m = len(C)
    D = squareform(pdist(C))
    np.fill_diagonal(D, np.inf)
    size = {i: float(sizes[i]) for i in range(m)}
    leaves = {i: frozenset([i]) for i in range(m)}
    dist = {(i, j): D[i, j] for i in range(m) for j in range(i + 1, m)}

    def getd(i, j):
        return dist[(i, j)] if i < j else dist[(j, i)]

    active = list(range(m))
    Z = []
    nxt = m
    for _ in range(m - 1):
        best = np.inf
        bi = bj = None
        for x in range(len(active)):
            ia = active[x]
            for y in range(x + 1, len(active)):
                ib = active[y]
                d = getd(ia, ib)
                if d < best:
                    best = d
                    bi, bj = ia, ib
        ni, nj = size[bi], size[bj]
        new_leaves = leaves[bi] | leaves[bj]
        for k in active:
            if k in (bi, bj):
                continue
            dik, djk = getd(bi, k), getd(bj, k)
            if method == "complete":
                nd = max(dik, djk)
            elif method == "average":
                nd = (ni * dik + nj * djk) / (ni + nj)
            else:
                raise ValueError(method)
            dist[(min(nxt, k), max(nxt, k))] = nd
        Z.append([bi, bj, best, len(new_leaves)])
        active.remove(bi)
        active.remove(bj)
        size[nxt] = ni + nj
        leaves[nxt] = new_leaves
        active.append(nxt)
        nxt += 1
    Z = np.array(Z, dtype=float)
    Z[:, 2] = np.maximum.accumulate(Z[:, 2])
    return Z


def lw_unit_test():
    """complete + unweighted-average must match scipy's topology."""
    from scipy.cluster.hierarchy import linkage, fcluster
    from sklearn.metrics import adjusted_rand_score as ARI
    rng = np.random.RandomState(0)
    C = rng.randn(60, 10)
    ok = True
    for method in ("complete", "average"):
        Zl = lw_linkage(C, np.ones(60), method)
        Zs = linkage(C, method=method)
        ok &= all(ARI(fcluster(Zl, t=k, criterion="maxclust"),
                      fcluster(Zs, t=k, criterion="maxclust")) > 0.999 for k in [3, 5, 10, 20])
    return bool(ok)


# ---------------------------------------------------------------- writers / provenance
def file_sha1(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()[:12]


def write_json(name, payload):
    payload = dict(payload)
    payload.setdefault("_meta", {})
    payload["_meta"].update(dict(seed=SEED, fast=FAST, npair=NPAIR, nboot=NBOOT, null=NULL,
                                 written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    path = os.path.join(JSONDIR, name if name.endswith(".json") else name + ".json")
    json.dump(payload, open(path, "w", encoding="utf-8"), indent=2)
    return path


def write_tex(name, text):
    path = os.path.join(TEXDIR, name if name.endswith(".tex") else name + ".tex")
    open(path, "w", encoding="utf-8").write(text.rstrip() + "\n")
    return path


def env_stamp():
    import scipy, sklearn, pandas
    return dict(python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, pandas=pandas.__version__, seed=SEED)
