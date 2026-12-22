# What Is Semantic in Hierarchies Induced from Sentence Embeddings? A Control-Anchored Audit

Code and data to reproduce every experiment in the paper of the same title.

> This is an anonymized release for double-blind peer review. It contains no author names,
> affiliations, or external links. Please keep it anonymous if you redistribute it.

---

## 1. What this project is about (plain language)

If you run hierarchical clustering on sentence-embedding vectors, you get a tree. Read top to
bottom, that tree *looks* meaningful: broad themes near the root, fine distinctions near the leaves.
It is tempting to say the encoder has "discovered a semantic hierarchy."

This project asks a simple question: **how much of that apparent hierarchy is really about meaning,
and how much is just what any clustering of any high-dimensional vectors would produce?**

The answer matters because a convincing-looking dendrogram is easy to over-read. Our approach is an
**audit**: instead of trusting the picture, we compare the induced tree against explicit controls
and against the external gold taxonomies of three labelled corpora. The headline finding is
deliberately measured:

- The tree does carry **real, statistically clear topical signal** that lines up with the gold
  taxonomy (it is not noise), **but the effect is modest**.
- That signal is **largely not specific to learned semantics**: the same fine-to-coarse structure
  shows up for random/noise representations and for a plain TF-IDF (bag-of-words) baseline.
- The hierarchy itself gives **no real advantage** over flat clustering when you just want groups at
  a fixed resolution.

In short, what is "semantic" in these hierarchies is better described as **topical, modest, and not
uniquely a product of the hierarchy**. The code below is the evidence for each of those statements.

## 2. The audit: four checks

Every experiment is one of four checks. Keeping them separate is the whole point of the method.

| Check | Question | Control it is anchored against |
|---|---|---|
| **1. Construction fidelity** | Does the tree faithfully encode the geometry it was built from? | the base-cluster centroid distances it is fitted on |
| **2. Pattern specificity** | Is the fine→coarse structure *specific to learned embeddings*? | random/noise representations and a TF-IDF (lexical) tree |
| **3. External relational alignment** | Do tree distances track the *gold* label taxonomy, beyond raw cosine? | a shuffled-leaf null; a strong embedding-only predictor |
| **4. Single-cut advantage** | Does cutting the tree beat flat k-means at a fixed resolution? | independently fitted flat k-means (with its seed-to-seed noise band) |

The central statistic for Check 3 is a **partial Spearman correlation**
`rho(gold-distance, tree-distance | cosine)`: how much the tree's cophenetic distances agree with
gold-label distances *after removing* what plain cosine similarity already explains. A positive value
that survives the controls is the only thing we count as evidence of added relational structure.

## 3. Repository layout

```
.
├── README.md                 you are here
├── LICENSE                   MIT (anonymous)
├── requirements.txt          pinned, tested versions
├── run_all.py                one command to run phase-0 + every experiment
├── src/                      all analysis code (flat, each script is standalone)
│   ├── common.py             paths, config, the single relational estimator, loaders, writers
│   ├── weighted_ward.py      size-weighted Ward linkage (the audited tree), with a unit test
│   ├── phase0_reproduce.py   recompute the baseline and diff vs data/reference/ (the repro check)
│   ├── e1_embedding_only.py  Check 3: tree vs strong/simple embedding-only predictors
│   ├── e2_paired_tfidf_vs_neural.py   Check 2: paired neural-vs-TF-IDF relational difference
│   ├── e3_flat_seed_variability.py    Check 4: flat k-means seed-to-seed noise band
│   ├── e4_multiplicity.py             Check 4: tree-vs-flat AMI with BH/Holm correction
│   ├── e5_null_1000.py                Check 3: shuffled-leaf null, 1,000 permutations
│   ├── e6_linkage_robustness.py       robustness: average/complete linkage
│   ├── e7_20ng_altgrouping.py         robustness: alternative 20NG coarse grouping
│   ├── e9_example_tree.py             a concrete example dendrogram (Check 2 caveat)
│   ├── e10_tree_seed.py               tree-side seed variability (twin of e3)
│   ├── e1_refit_across_trees.py       does the Check-3 residual survive reseeding?
│   └── tfidf_refit_per_seed.py        per-seed neural-minus-TF-IDF gap
├── data/                     cache (projected embeddings + trees), texts, reference numbers
│   └── README.md             full description of every data file and its provenance
├── expected_results/         the JSON outputs from our run, to diff against yours
└── outputs/                  created by run_all.py (json/, tex/, figs/, logs/)
```

Each script in `src/` is self-contained: it imports `common`, loads what it needs from `data/`, and
writes a JSON (and usually a LaTeX table) into `outputs/`. There is no hidden global state.

## 4. Quickstart

```bash
# 1. Install (Python 3.11 recommended)
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Quick end-to-end plumbing test (~a few minutes; tiny bootstrap/null counts, not paper numbers)
SRW_FAST=1 python run_all.py          # Windows PowerShell: $env:SRW_FAST=1; python run_all.py

# 3. Reproduce the baseline and check it against the shipped reference numbers
python src/phase0_reproduce.py        # prints reproduces_3dp=True on a faithful run

# 4. Full run: phase-0 + every experiment (resume-safe; a few hours on a CPU)
python run_all.py
```

`run_all.py` skips any step whose output already exists (pass `--force` to redo), logs each step to
`outputs/logs/`, continues past a failing step, and writes `outputs/SUMMARY.md`. Individual
experiments can also be run directly, e.g. `python src/e2_paired_tfidf_vs_neural.py`.

**Offline note.** DBpedia and 20 Newsgroups run fully offline from the shipped cache and texts. Only
the **Web of Science TF-IDF control** (part of `e2`, the `e1` TF-IDF arm, and `tfidf_refit_per_seed`)
needs the raw WoS abstracts, which are streamed from the Hugging Face Hub; install the optional
`datasets` package (see `requirements.txt`) for it. Without a network those WoS TF-IDF arms skip
cleanly and everything else still completes.

## 5. Reproducing the paper: script → what it computes

| Script | Check | What it produces |
|---|---|---|
| `phase0_reproduce.py` | 1, 3, 4 | baseline relational rho + document-blocked CI + null z, and Ward-vs-flat cut cost, diffed vs `data/reference/` |
| `e1_embedding_only.py` | 3 | partial rho of the tree given a strong (gradient-boosted) and a simple predictor, with document-blocked CIs; DBpedia Delta-R^2 |
| `e2_paired_tfidf_vs_neural.py` | 2 | paired difference `rho_neural - rho_tfidf` with a bootstrap CI (CI containing 0 = indistinguishable) |
| `e3_flat_seed_variability.py` | 4 | flat k-means cut-cost and AMI bands over 30 seeds (the baseline's own noise) |
| `e4_multiplicity.py` | 4 | tree-vs-flat AMI across 14 cells with Benjamini–Hochberg (FDR) and Holm (FWER) correction |
| `e5_null_1000.py` | 3 | the shuffled-leaf null at 1,000 permutations (tighter z and permutation p) |
| `e6_linkage_robustness.py` | robustness | the relational test and cut cost under average and complete linkage |
| `e7_20ng_altgrouping.py` | robustness | 20NG under a religion-unifying alternative coarse grouping |
| `e9_example_tree.py` | illustration | one truncated example dendrogram + a top-level purity summary |
| `e10_tree_seed.py` | robustness | the relational rho across 20 tree refits (tree-side variability) |
| `e1_refit_across_trees.py` | 3 | the strong-predictor residual recomputed over the 20 refit trees (does it survive reseeding?) |
| `tfidf_refit_per_seed.py` | 2 | the neural-minus-TF-IDF gap paired across 20 refit seeds |

`expected_results/` holds the JSON from our own full run; after you run, diff your
`outputs/json/*.json` against it.

## 6. Expected headline numbers

**Check 3 — external relational alignment** (partial Spearman rho, with a document-blocked 95%
interval; all six exclude zero, all with large shuffled-leaf null z). These are the values
`phase0_reproduce.py` recomputes from the cache and matches to 3 decimals:

| Dataset | Encoder | rho | 95% interval | null z (1,000 perm) |
|---|---|---|---|---|
| DBpedia | SBERT | 0.273 | [0.258, 0.284] | 32.0 |
| DBpedia | LaBSE | 0.191 | [0.176, 0.202] | 18.3 |
| Web of Science | SBERT | 0.306 | [0.296, 0.315] | 38.2 |
| Web of Science | LaBSE | 0.266 | [0.260, 0.279] | 46.6 |
| 20 Newsgroups | SBERT | 0.340 | [0.336, 0.362] | 44.3 |
| 20 Newsgroups | LaBSE | 0.226 | [0.214, 0.242] | 32.9 |

Real and clearly non-zero, but modest in size — and `e2`/`tfidf_refit_per_seed` show a lexical
TF-IDF tree reaches a comparable range on at least one setting, which is why Check 2 matters.

**Check 4 — single-cut advantage.** The Ward cut is essentially tied with flat k-means at the fine
resolution (within ~1% on five of six settings; the one visible gap, 20NG/SBERT at ~8.5%, has Ward
*worse*, not better). Cutting the tree buys no partition-quality advantage over flat clustering.

(Exact per-cell values are in `data/reference/` and in `expected_results/`.)

## 7. Method details worth knowing

- **One estimator, everywhere.** The partial-Spearman estimator (`resid_rank` / `partial_spearman`
  in `common.py`) is the single relational statistic used by every script, so all numbers are
  directly comparable.
- **Gold-path distance.** Distance between two documents is `2 x (number of mismatched taxonomy
  levels)` — the natural metric on a nested gold hierarchy (`gdist_vec`).
- **Document-blocked bootstrap.** Confidence intervals resample *documents*, not pairs, and
  regenerate the pairs from the resampled documents. This respects the dependence between pairs that
  share a document and prevents over-tight intervals.
- **Shuffled-leaf null.** The null permutes which base cluster sits where in the tree while keeping
  the tree's shape fixed, isolating "does this particular arrangement align with gold" from "does any
  tree of this shape."
- **Size-weighted Ward.** Running scipy's Ward directly on centroids wrongly treats every base
  cluster as a single point. `weighted_ward.py` carries the real base-cluster sizes through every
  merge (exact ESS recurrence) and is unit-tested to agree with scipy on the equal-size case.
- **Document-level separation in Check 3.** The predictor baselines train and test on pairs drawn
  from disjoint document sets, so a positive tree residual cannot be the predictor memorising test
  documents.

## 8. Determinism, runtime, requirements

- **Seed.** Everything uses `SEED=42`; each experiment seeds its own generator.
- **Threads.** `common.py` pins `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1` before
  sklearn is imported, so k-means is bit-reproducible run to run. All tree/relational numbers are
  thread-independent; only flat-baseline costs can otherwise drift at the 3rd–4th decimal.
- **Versions.** Pinned in `requirements.txt` (NumPy 2.2.6, SciPy 1.14.1, scikit-learn 1.8.0,
  pandas 2.3.3, matplotlib 3.10.8; tested on Python 3.11.9). Major-version changes to scikit-learn
  can shift k-means tie-breaking slightly.
- **Runtime.** `SRW_FAST=1 python run_all.py` is a few minutes. A full run is a few hours on a
  normal multi-core CPU; no GPU is required (the encoders are frozen and their outputs are cached).
- **Hardware.** CPU only; peak memory is a few GB.

## 9. Data and license

See [`data/README.md`](data/README.md) for a full description of every file, how the cache was
produced, and dataset sources/licences. The code is released under the MIT License (`LICENSE`).
The **data files follow their original source licences, not MIT** — in particular the DBpedia-derived
sample is CC BY-SA 3.0 (share-alike); see the licensing note in [`data/README.md`](data/README.md).
