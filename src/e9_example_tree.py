"""E9 - One small example dendrogram (the audit's object, shown concretely).

A paper that questions the semantic reading of dendrograms should still show one. We render a small
example tree from the DBpedia/SBERT size-weighted Ward linkage (the real audited object), truncated
to its top ~18 nodes, with each shown node labelled by the majority top-level gold class of the base
clusters it contains. The caption states explicitly that the shape alone is not diagnostic: the same
fine-to-coarse gradient appears for noise and TF-IDF representations. Output:
figs/e9_example_tree.pdf/.png, tex/e9_example_tree.tex
"""

# Pin BLAS / OpenMP to a single thread BEFORE numpy is imported, for reproducible k-means and
# to avoid a native OpenBLAS thread-metadata crash in the SVD path on many-core machines.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, fcluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as cm

P_TRUNC = 18


def main():
    c = cm.load_cell("dbpedia", "SBERT")
    Zw, lab, meta = c["Zw"], c["lab"], c["meta"]
    lvl1 = np.asarray(meta["gold"][meta["levels"][0]])          # 9 top classes
    # majority level-1 label of each base cluster (leaf of the 300-leaf tree)
    K = Zw.shape[0] + 1
    base_major = []
    for k in range(K):
        items = np.where(lab == k)[0]
        if len(items) == 0:
            base_major.append("?")
        else:
            vals, cnts = np.unique(lvl1[items], return_counts=True)
            base_major.append(str(vals[cnts.argmax()]))
    base_major = np.array(base_major)

    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif",
                         "font.serif": ["Times New Roman", "DejaVu Serif"]})
    fig, ax = plt.subplots(figsize=(6.3, 3.2))

    def llf(idx):
        if idx < K:
            return base_major[idx]
        return ""
    dendrogram(Zw, truncate_mode="lastp", p=P_TRUNC, leaf_rotation=90, leaf_font_size=7,
               color_threshold=0, above_threshold_color="#444444", ax=ax)
    ax.set_ylabel("merge height (Ward)", fontsize=9)
    ax.set_xlabel("base-cluster groups (truncated; labelled by majority top-level gold class)", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7)
    fig.tight_layout(pad=0.4)
    fig.savefig(os.path.join(cm.FIGDIR, "e9_example_tree.pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(cm.FIGDIR, "e9_example_tree.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # a compact level-1 purity summary at a few cuts (context for the caption)
    purity = {}
    for kcut in [9, 18, 30]:
        cut = fcluster(Zw, t=kcut, criterion="maxclust")[lab]
        tot = 0
        for g in np.unique(cut):
            m = cut == g
            vals, cnts = np.unique(lvl1[m], return_counts=True)
            tot += cnts.max()
        purity[kcut] = round(float(tot / len(lvl1)), 3)
    cm.write_json("e9_example_tree", dict(experiment="E9", tree="dbpedia_SBERT_Zw",
                                          p_trunc=P_TRUNC, majority_level1_purity_at_cut=purity))
    cm.write_tex("e9_example_tree", r"""\begin{figure}[t]
\centering
\includegraphics[width=\columnwidth]{figs/e9_example_tree.pdf}
\caption{A size-weighted Ward tree over DBpedia/SBERT base clusters (truncated), each node labelled
by its majority top-level gold class. The declining-cohesion shape is visually convincing, but by
Check~2 the shape alone is not diagnostic of learned semantics: the same fine-to-coarse gradient
appears for noise and TF--IDF representations.}
\label{fig:example-tree}
\end{figure}""")
    print(f"E9 done. level-1 majority purity at cuts: {purity}")


if __name__ == "__main__":
    main()
