# Data

This folder makes the audit reproducible offline. It ships the **projected embeddings and fitted
trees** (not raw encoder weights), the **text samples** needed for the lexical control, and the
**reference numbers** used by the reproduction check. Nothing here is large: the whole folder is
about 36 MB.

```
data/
  cache/        projected embeddings, base-cluster labels, centroids, Ward trees, gold taxonomies
  texts/        raw document text for DBpedia and 20 Newsgroups (for the TF-IDF control tree)
  reference/    the baseline relational and cut-cost numbers, for the phase-0 reproduction diff
```

## `cache/` — the frozen per-setting artifacts

Six settings: three datasets (`dbpedia`, `wos`, `20ng`) x two frozen sentence encoders
(`SBERT` = `all-mpnet-base-v2`, `LaBSE`). For each `{dataset}_{encoder}` there are six files:

| file | contents | shape / type |
|---|---|---|
| `*_P.npy` | projected document embeddings (L2-normalised, PCA to 36% cumulative variance) | `(n_docs, d)` float |
| `*_labels.npy` | base-cluster id per document (k-means, K=300) | `(n_docs,)` int |
| `*_centroids.npy` | the K=300 base-cluster centroids | `(300, d)` float |
| `*_Z.npy` | scipy linkage over centroids, unweighted (reference) | `(299, 4)` float |
| `*_Zw.npy` | **size-weighted Ward** linkage over centroids (the audited tree) | `(299, 4)` float |
| `*_gold.json` | the gold taxonomy: ordered level names + per-level label arrays | JSON |

Gold taxonomies (nested, coarse → fine):

| dataset | docs | levels (`#classes`) |
|---|---|---|
| DBpedia  | 29,774 | `l1` (9), `l2` (70), `l3` (219) |
| Web of Science | 30,000 | `domain` (7), `area` (141) |
| 20 Newsgroups | 15,000 | `parent` (7), `leaf` (20) |

The projected dimension `d` differs per setting because each is truncated at 36% cumulative PCA
variance (e.g. DBpedia/SBERT `d=28`, WoS/SBERT `d=26`, 20NG/SBERT `d=33`).

### How the cache was produced (upstream pipeline)

For each setting the raw documents were embedded once with the **frozen** encoder (no fine-tuning),
then: `L2-normalise -> PCA (keep 36% cumulative variance) -> truncate` gives `*_P.npy`;
`KMeans(K=300, n_init=10, seed=42)` on `P` gives `*_labels.npy` and `*_centroids.npy`; a
**size-weighted Ward** linkage over the centroids (each weighted by its base-cluster size; see
`src/weighted_ward.py`) gives `*_Zw.npy`. Encoder weights and the raw embedding step are **not**
needed to reproduce any number in the paper and are therefore not shipped; the pipeline above is
fully specified in `src/common.py` (`tfidf_space`, `weighted_pipeline`) and `src/weighted_ward.py`,
and the TF-IDF control is rebuilt from the texts below at run time.

## `texts/` — raw text for the lexical control

`dbpedia_sample.json` and `newsgroups_sample.json` hold the raw document strings (same order and
universe as the matching `cache/` cells), used to build the TF-IDF control tree
(`TF-IDF -> SVD(300) -> L2 -> PCA@36%`, identical downstream pipeline to the neural trees).
Web of Science text is **not** shipped; the WoS TF-IDF arm streams the abstracts from the Hugging
Face Hub (`river-martin/web-of-science-with-label-texts`) at run time and skips cleanly if there is
no network, so every other result still runs offline.

## `reference/` — baseline numbers for the reproduction check

`relational_reference.csv` and `cutcost_reference.csv` hold the baseline relational statistics
(partial Spearman rho, document-blocked 95% CI, shuffled-leaf null z) and the Ward-vs-flat cut costs.
`src/phase0_reproduce.py` recomputes both from `cache/` and diffs against these to 3 decimal places,
printing `reproduces_3dp=True` on a faithful run.

## Dataset sources and licences

- **DBpedia ontology classes** — derived from DBpedia/Wikipedia, CC BY-SA 3.0.
- **20 Newsgroups** — the classic public newsgroup corpus, widely redistributed for research.
- **Web of Science (WoS46985 / label texts)** — obtained via the public Hugging Face dataset above;
  consult its dataset card for terms. Only a 30,000-document sample is used.

These samples are included solely to reproduce the analysis in the paper.

> **Data licensing note.** The repository's MIT `LICENSE` covers the **code** only. The **data files
> in this folder follow their original source licences**, not MIT. In particular the DBpedia-derived
> text and labels are **CC BY-SA 3.0** (share-alike): if you redistribute or build on them, you must
> preserve attribution and share under the same licence. The 20 Newsgroups and Web of Science samples
> remain under their respective upstream terms. Treat each dataset under its own licence above.
