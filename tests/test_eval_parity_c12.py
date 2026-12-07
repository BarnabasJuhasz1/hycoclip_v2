"""scripts/evaluate.py and scripts/eval_*_modes.py --modes dist,ang give identical numbers on c12.

GPU job, about 1.5 h (full ImageNet + 17 classification sets, COCO, Flickr30k). Runs, on
output/training/c12/checkpoint_00020000.pth:
  evaluate.py  eval_zero_shot_retrieval / eval_zero_shot_classification / eval_hierarchical_metrics
               --modes dist,ang                                          -> <workdir>/evaluate_*.json
  eval_retrieval_modes.py --modes dist,ang                               -> <workdir>/retrieval_modes.tsv
  eval_zeroshot_modes.py  --modes dist,ang (classifier hyperbolic)       -> <workdir>/zeroshot_modes.tsv
and requires every recall / accuracy / hierarchical metric to be EXACTLY equal (same embeddings,
same float64 scoring code). It also compares with the modes outputs written before the two paths
shared one implementation (output_validation/eval_audit/new_*_modes_c12.tsv, 2026-10-22), so a
refactor that changed numbers would show up.

    python tests/test_eval_parity_c12.py [--workdir DIR] [--skip-run]
"""
import argparse
import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CK = "/leonardo_scratch/fast/IscrC_TBSP/anja/output/training/c12/checkpoint_00020000.pth"
CFG = "configs/fixed/c12.py"
MODES = ("dist", "ang")
RET_KEYS = ("coco_t2i_r5", "coco_t2i_r10", "coco_i2t_r5", "coco_i2t_r10",
            "flickr30k_t2i_r5", "flickr30k_t2i_r10", "flickr30k_i2t_r5", "flickr30k_i2t_r10", "recall_mean")
HIER_KEYS = ("TIE", "LCA", "J", "PH", "RH")
PRE_REFACTOR = {"retrieval": "output_validation/eval_audit/new_retrieval_modes_c12.tsv",
                "zeroshot": "output_validation/eval_audit/new_zeroshot_modes_c12.tsv"}


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run([sys.executable] + cmd, cwd=ROOT, check=True, env={**os.environ, "PYTHONPATH": ROOT})


def tsv_by_mode(path):
    with open(os.path.join(ROOT, path)) as f:
        return {r["mode"]: r for r in csv.DictReader(f, delimiter="\t") if r.get("arm") != "arm"}


def compare(name, a: dict, b: dict) -> int:
    """Count keys whose values differ; print every comparison."""
    bad = 0
    for k in a:
        x, y = float(a[k]), float(b[k])
        ok = x == y
        bad += not ok
        print(f"  {'ok  ' if ok else 'DIFF'} {name:28s} {k:28s} {x!r:>22s} {y!r:>22s}")
    return bad


def main(_A):
    w = _A.workdir
    os.makedirs(os.path.join(ROOT, w), exist_ok=True)
    if not _A.skip_run:
        for E in ("eval_zero_shot_retrieval", "eval_zero_shot_classification", "eval_hierarchical_metrics"):
            run(["scripts/evaluate.py", "--config", f"configs/{E}.py", "--checkpoint-path", CK,
                 "--train-config", CFG, "--modes", ",".join(MODES), "--output-json", f"{w}/evaluate_{E}.json"])
        for f in ("retrieval_modes.tsv", "zeroshot_modes.tsv", "zeroshot_modes_ustats.tsv"):
            if os.path.exists(os.path.join(ROOT, w, f)):
                os.remove(os.path.join(ROOT, w, f))
        run(["scripts/eval_retrieval_modes.py", "--config", CFG, "--checkpoint", CK, "--arm", "c12",
             "--modes", ",".join(MODES), "--out", f"{w}/retrieval_modes.tsv"])
        run(["scripts/eval_zeroshot_modes.py", "--config", CFG, "--checkpoint", CK, "--arm", "c12",
             "--modes", ",".join(MODES), "--out", f"{w}/zeroshot_modes.tsv"])

    ev = {E: json.load(open(os.path.join(ROOT, w, f"evaluate_{E}.json")))
          for E in ("eval_zero_shot_retrieval", "eval_zero_shot_classification", "eval_hierarchical_metrics")}
    ret, zs = tsv_by_mode(f"{w}/retrieval_modes.tsv"), tsv_by_mode(f"{w}/zeroshot_modes.tsv")
    datasets = [k[len("dist_"):] for k in ev["eval_zero_shot_classification"] if k.startswith("dist_")]

    bad = 0
    print("\n[1] evaluate.py vs eval_*_modes.py (same run)")
    for m in MODES:
        bad += compare(f"retrieval/{m}", {k: ev["eval_zero_shot_retrieval"][f"{m}_{k}"] for k in RET_KEYS},
                       {k: ret[m][k] for k in RET_KEYS})
        bad += compare(f"classification/{m}", {d: ev["eval_zero_shot_classification"][f"{m}_{d}"] for d in datasets},
                       {d: zs[m][d] for d in datasets})
        bad += compare(f"hierarchical/{m}", {k: ev["eval_hierarchical_metrics"][f"{m}_{k}"] for k in HIER_KEYS},
                       {k: zs[m][k] for k in HIER_KEYS})

    print("\n[2] eval_*_modes.py now vs before the shared implementation (pre-refactor outputs)")
    old_ret, old_zs = tsv_by_mode(PRE_REFACTOR["retrieval"]), tsv_by_mode(PRE_REFACTOR["zeroshot"])
    for m in MODES:
        bad += compare(f"retrieval/{m} pre-refactor", {k: ret[m][k] for k in RET_KEYS}, {k: old_ret[m][k] for k in RET_KEYS})
        keys = list(datasets) + list(HIER_KEYS)
        bad += compare(f"zeroshot/{m} pre-refactor", {k: zs[m][k] for k in keys}, {k: old_zs[m][k] for k in keys})

    print(f"\n{'PASS' if bad == 0 else f'FAIL ({bad} values differ)'}")
    sys.exit(bad != 0)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workdir", default="output_validation/eval_audit/parity_c12")
    p.add_argument("--skip-run", action="store_true", help="Only compare outputs already in --workdir.")
    main(p.parse_args())
