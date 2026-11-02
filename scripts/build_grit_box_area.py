"""
Per-shard box-area sidecar for `HierChainGroundedMapper(box_area_folder=...)`.

The GRIT TARs (utils/prepare_GRIT_webdataset.py, resize_mode="border") keep each box
only as a 224x224 crop padded to a square, so the box size is lost there. This script
recovers it from the GRIT-20M metadata (zzliang/GRIT, grit-20m/coyo_*_snappy.parquet):

  * key -> row: TAR keys are img2dataset keys, 10**4 * shard + index. img2dataset
    reads the 21 parquet files in sorted (lexicographic) order and numbers their
    shards of 10**4 rows consecutively, so shard s lives in the file whose
    cumulative shard range contains it, at row (s - first shard of that file) * 10**4
    + index. Files are 10**6 rows except coyo_20 (508818 rows, 51 shards), which sorts
    12th. Checked on every sample: child.txt == caption.
  * parentNNN -> box: prepare_GRIT_webdataset.py walks noun_chunks, then ref_exps, and
    keeps the FIRST box of each distinct term caption[start:end] (later duplicates are
    skipped even when the first one failed its size filter). parentNNN.txt is that
    term, so each parent maps to exactly one box.
  * ratio = (x2 - x1) * (y2 - y1) of the normalised box, clipped to [0, 1]: drawn box
    area / image area.

Output: <out-dir>/<shard>.json = {key: [ratio of parent000, parent001, ...]} with null
for a parent whose text matches no box, and <out-dir>/_summary.json.

Needs pyarrow (not in hycoclipFT; the miniconda base python has it):

    python scripts/build_grit_box_area.py --tar-dir datasets/train/GRIT/tar_fitted \
        --parquet-dir <...>/GRIT/grit-20m --out-dir datasets/train/GRIT/box_area --workers 21
"""
from __future__ import annotations

import argparse
import bisect
import glob
import json
import math
import os
import tarfile
from collections import defaultdict
from multiprocessing import Pool

import pyarrow.parquet as pq

ROWS_PER_SHARD = 10**4
THRESHOLDS = (0.5, 0.9, 0.95)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--tar-dir", default="datasets/train/GRIT/tar_fitted")
parser.add_argument("--parquet-dir", required=True)
parser.add_argument("--out-dir", default="datasets/train/GRIT/box_area")
parser.add_argument("--shards", nargs="*", default=None, help="Only these shard ids (e.g. 00000 02050).")
parser.add_argument("--workers", type=int, default=21)


def first_key(tar_path: str) -> int:
    with tarfile.open(tar_path) as tf:
        for member in tf:
            if member.isfile():
                return int(member.name.split(".", 1)[0])
    raise ValueError(f"{tar_path} is empty")


def read_tar_texts(tar_path: str) -> dict:
    """{key: {"child.txt": ..., "numparents.txt": ..., "parentNNN.txt": ...}}"""
    samples = defaultdict(dict)
    with tarfile.open(tar_path) as tf:
        for member in tf:
            if member.isfile() and member.name.endswith(".txt"):
                key, _, ext = member.name.partition(".")
                samples[key][ext] = tf.extractfile(member).read().decode("utf-8")
    return samples


def term_boxes(caption: str, noun_chunks, ref_exps) -> dict:
    """term -> normalised (x1, y1, x2, y2) of its first occurrence, prepare_GRIT_webdataset order."""
    boxes = {}
    for chunk in list(noun_chunks or []) + list(ref_exps or []):
        term = caption[int(chunk[0]):int(chunk[1])]
        if term not in boxes:
            boxes[term] = chunk[2:6]
    return boxes


def area_ratio(box) -> float:
    x1, y1, x2, y2 = (min(max(float(v), 0.0), 1.0) for v in box)
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def shard_starts(parquet_files: list[str]) -> list[int]:
    """First img2dataset shard id of each (sorted) parquet file."""
    starts, s = [], 0
    for path in parquet_files:
        starts.append(s)
        s += math.ceil(pq.ParquetFile(path).metadata.num_rows / ROWS_PER_SHARD)
    return starts


def locate(key: int, starts: list[int]) -> tuple[int, int]:
    """(file index, row) of an img2dataset key."""
    shard, index = divmod(key, ROWS_PER_SHARD)
    file_idx = bisect.bisect_right(starts, shard) - 1
    return file_idx, (shard - starts[file_idx]) * ROWS_PER_SHARD + index


def process_file(job) -> dict:
    """All TARs whose keys live in one parquet file."""
    parquet_path, file_idx, starts, tar_paths, out_dir = job
    table = pq.read_table(parquet_path, columns=["caption", "noun_chunks", "ref_exps"])
    captions = table.column("caption")
    noun_chunks = table.column("noun_chunks")
    ref_exps = table.column("ref_exps")
    stats = defaultdict(int)
    for tar_path in tar_paths:
        shard = os.path.splitext(os.path.basename(tar_path))[0]
        out = {}
        for key, texts in read_tar_texts(tar_path).items():
            k = int(key)
            n_par = int(texts.get("numparents.txt", "0").strip() or 0)
            parents = [texts.get(f"parent{i:03d}.txt") for i in range(n_par)]
            stats["samples"] += 1
            stats["parents"] += n_par
            key_file, row = locate(k, starts)
            if key_file != file_idx:
                stats["key_in_other_file"] += 1
                out[key] = [None] * n_par
                continue
            caption = captions[row].as_py()
            if texts.get("child.txt") != str(caption):
                stats["caption_mismatch"] += 1
                out[key] = [None] * n_par
                continue
            boxes = term_boxes(caption, noun_chunks[row].as_py(), ref_exps[row].as_py())
            ratios = [area_ratio(boxes[p]) if p in boxes else None for p in parents]
            stats["parents_unmatched"] += sum(r is None for r in ratios)
            out[key] = ratios
        with open(os.path.join(out_dir, f"{shard}.json"), "w") as f:
            json.dump(out, f)
        stats["tars"] += 1
    return dict(stats)


def summarize(out_dir: str, shards: list[str]) -> dict:
    """Per-box and drawn-box (uniform draw per sample, as the mapper does) fractions >= each threshold."""
    n_samples = n_boxes = 0
    per_box = defaultdict(float)
    drawn = defaultdict(float)
    for shard in shards:
        with open(os.path.join(out_dir, f"{shard}.json")) as f:
            for ratios in json.load(f).values():
                known = [r if r is not None else -1.0 for r in ratios]
                if not known:
                    continue
                n_samples += 1
                n_boxes += len(known)
                for t in THRESHOLDS:
                    hits = sum(r >= t for r in known)
                    per_box[t] += hits
                    drawn[t] += hits / len(known)
    return {
        "shards": len(shards), "samples": n_samples, "boxes": n_boxes,
        "per_box_frac_ge": {str(t): per_box[t] / max(1, n_boxes) for t in THRESHOLDS},
        "drawn_box_frac_ge": {str(t): drawn[t] / max(1, n_samples) for t in THRESHOLDS},
    }


def main(_A):
    os.makedirs(_A.out_dir, exist_ok=True)
    parquet_files = sorted(glob.glob(os.path.join(_A.parquet_dir, "*.parquet")))
    tar_paths = sorted(glob.glob(os.path.join(_A.tar_dir, "*.tar")))
    if _A.shards:
        wanted = set(_A.shards)
        tar_paths = [p for p in tar_paths if os.path.splitext(os.path.basename(p))[0] in wanted]
    print(f"{len(parquet_files)} parquet files, {len(tar_paths)} TARs", flush=True)

    starts = shard_starts(parquet_files)
    with Pool(_A.workers) as pool:
        file_of = pool.map(first_key, tar_paths, chunksize=8)
    groups = defaultdict(list)
    for tar_path, k in zip(tar_paths, file_of):
        groups[locate(k, starts)[0]].append(tar_path)
    jobs = [(parquet_files[i], i, starts, paths, _A.out_dir) for i, paths in sorted(groups.items())]
    print("TARs per parquet file:", {i: len(p) for i, p in sorted(groups.items())}, flush=True)

    totals = defaultdict(int)
    with Pool(min(_A.workers, len(jobs))) as pool:
        for stats in pool.imap_unordered(process_file, jobs):
            for k, v in stats.items():
                totals[k] += v
            print(f"done {totals['tars']}/{len(tar_paths)} TARs", flush=True)

    shards = [os.path.splitext(os.path.basename(p))[0] for p in tar_paths]
    summary = {"counts": dict(totals), "all": summarize(_A.out_dir, shards)}
    with open(os.path.join(_A.out_dir, "_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(parser.parse_args())
