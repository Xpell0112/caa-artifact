"""
Run the whole audit end to end.

Runs phase0 (the reproduction check) and every experiment as an isolated subprocess, in order.
Each step:
  - is skipped if its output JSON already exists (resume-safe) unless --force;
  - logs stdout + stderr to outputs/logs/<id>.log;
  - records status + wall time in outputs/MANIFEST.json.
A failing step is logged and the run CONTINUES, so one slow or environment-specific experiment (for
example the WoS TF-IDF arm with no network) does not sink the rest. A SUMMARY.md is written at the end.

Usage:
    python run_all.py              # full run, resume-safe (a few hours on CPU)
    python run_all.py --force      # re-run everything
    SRW_FAST=1 python run_all.py   # quick end-to-end plumbing test (tiny bootstrap/null counts)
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
import time
import subprocess

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "outputs")
LOGS = os.path.join(OUT, "logs")
JSONDIR = os.path.join(OUT, "json")
os.makedirs(LOGS, exist_ok=True)

# (id, script in src/, expected output relative to outputs/) used for resume
STEPS = [
    ("phase0",      "phase0_reproduce.py",       "phase0/repro_a1_a3.json"),
    ("e1",          "e1_embedding_only.py",      "json/e1_embedding_only.json"),
    ("e2",          "e2_paired_tfidf_vs_neural.py", "json/e2_paired_tfidf_vs_neural.json"),
    ("e3",          "e3_flat_seed_variability.py", "json/e3_flat_seed_variability.json"),
    ("e4",          "e4_multiplicity.py",        "json/e4_multiplicity.json"),
    ("e5",          "e5_null_1000.py",           "json/e5_null_1000.json"),
    ("e6",          "e6_linkage_robustness.py",  "json/e6_linkage_robustness.json"),
    ("e7",          "e7_20ng_altgrouping.py",    "json/e7_20ng_altgrouping.json"),
    ("e9",          "e9_example_tree.py",        "json/e9_example_tree.json"),
    ("e10",         "e10_tree_seed.py",          "json/e10_tree_seed.json"),
    ("e1_refit",    "e1_refit_across_trees.py",  "json/e1_refit_across_trees.json"),
    ("tfidf_refit", "tfidf_refit_per_seed.py",   "json/tfidf_refit_per_seed.json"),
]


def main():
    force = "--force" in sys.argv
    manifest = {}
    mpath = os.path.join(OUT, "MANIFEST.json")
    if os.path.exists(mpath):
        manifest = json.load(open(mpath))
    t0 = time.time()
    for sid, script, expect in STEPS:
        exp = os.path.join(OUT, expect)
        if os.path.exists(exp) and not force:
            print(f"[skip] {sid} (output exists: {expect})", flush=True)
            manifest[sid] = {**manifest.get(sid, {}), "status": "skipped-exists"}
            continue
        print(f"[run ] {sid}: {script}", flush=True)
        log = os.path.join(LOGS, f"{sid}.log")
        st = time.time()
        with open(log, "w", encoding="utf-8") as lf:
            r = subprocess.run([sys.executable, os.path.join(SRC, script)],
                               stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT, env=os.environ.copy())
        dt = round(time.time() - st, 1)
        ok = (r.returncode == 0 and os.path.exists(exp))
        manifest[sid] = dict(status="ok" if ok else "FAILED", returncode=r.returncode,
                             seconds=dt, log=f"logs/{sid}.log", output=expect)
        json.dump(manifest, open(mpath, "w"), indent=2)
        print(f"[{'ok  ' if ok else 'FAIL'}] {sid} in {dt}s (rc={r.returncode})", flush=True)
    total = round(time.time() - t0, 1)
    manifest["_total_seconds"] = total
    json.dump(manifest, open(mpath, "w"), indent=2)

    lines = ["# Run summary", "", f"Total wall time: {total}s", "",
             "| step | status | seconds | output |", "|---|---|---|---|"]
    for sid, script, expect in STEPS:
        m = manifest.get(sid, {})
        lines.append(f"| {sid} | {m.get('status','?')} | {m.get('seconds','-')} | {expect} |")
    open(os.path.join(OUT, "SUMMARY.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"\nRun complete in {total}s. See {os.path.join(OUT, 'SUMMARY.md')}")
    nfail = sum(1 for s, _, _ in STEPS if manifest.get(s, {}).get("status") == "FAILED")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
