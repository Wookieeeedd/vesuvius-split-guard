"""Optional. Verify a 100-batch paired comparison using the actual Villa sampler."""
from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile

import numpy as np

from demo import boxes_sha
from paired import place_at_retired
from pooled_geometry import read_plane
from public_data import CATALOG, MAIN, label, prepare

# Only these unmodified modules are needed for a sampling experiment.
# Checkout 728f25be9a086c530cfaed82836b3da0036dc1db in ScrollPrize/villa.
BLOBS = {
    "config.py": "fc7b29e4b340e23a373c3e1d8fe4c046d57e4b6a",
    "types.py": "3e43d9c105dd34c75a6aec3a67fc465a1cc369b0",
    "training/samplers.py": "ae0d14f0a8c865571b5d679fea3b17a3078592c8",
    "configs/aligned21_hybrid_3d2d.json": "d463e076411961ac43aa8dada13950ccd278ae32",
}


def vendor_modules(src, folder):
    """Check Git IDs and avoid importing the optional native rendering stack."""
    for name, blob in BLOBS.items():
        path = Path("vesuvius/ink_detection")/name
        data = (src/path).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest() != blob:
            raise ValueError(f"Different Villa version: {path}")
        dest = folder/path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
    for sub in ("vesuvius", "vesuvius/ink_detection", "vesuvius/ink_detection/training"):
        (folder/sub/"__init__.py").touch()
    sys.path.insert(0, str(folder))


def objects(data, cache, runs):
    from vesuvius.ink_detection.types import Patch, Segment

    known = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    by_case = {v["case"]: k for k, v in CATALOG.items()}
    offsets, all_patches, focus = {}, [], {}
    for i, ds in enumerate(data.datasets):
        for case in ds.sampling_representation_keys:
            if case not in by_case:
                continue
            key = by_case[case]
            sp = label(cache, key, "supervision_mask")
            segment = Segment(data_config=data, source=ds, dataset_idx=i, segment_relpath=case,
                              segment_name=case, segment_dir=sp.parent, image_volume="unused",
                              supervision_mask=sp, inklabels=label(cache, key, "inklabels"))
            arms = {"drop": [], "matched": []}
            with (runs/(key+".csv")).open(encoding="utf-8", newline="") as f:
                for r in csv.DictReader(f):
                    if r["role"] in arms:
                        box = tuple(int(r[q]) for q in ("z0", "y0", "x0", "z1", "y1", "x1"))
                        arms[r["role"]].append(Patch(segment=segment, bbox=box))
            for name, items in arms.items():
                if boxes_sha(items) != known[key][name]["boxes"]:
                    raise ValueError(f"Unexpected {key} {name} list")
            if key in MAIN:
                offsets[key] = len(all_patches), len(arms["drop"])
                focus[key] = [*arms.values(), place_at_retired(arms["drop"], arms["matched"])]
            all_patches.extend(arms["drop"])
    if len(all_patches) != 38408:
        raise ValueError("Incomplete lists")
    return all_patches, offsets, focus


def simulate(tmp, cache, runs, seeds):
    from vesuvius.ink_detection.config import InkDataConfig
    from vesuvius.ink_detection.training.samplers import build_sampling_policy

    config = json.loads((tmp/"vesuvius/ink_detection/configs/aligned21_hybrid_3d2d.json").read_text())
    # One aligned representation per segment, three scans. Keep their quotas.
    del config["fixed_scroll_prior"]["target_batch_counts"]["Paris4"]
    config["batch_size"] = 53
    data = InkDataConfig.from_mapping(config)
    items, offsets, focus = objects(data, cache, runs)
    drawn = {}
    for seed in seeds:
        d = replace(data, sampling=replace(data.sampling, seed=seed))
        # The sampler depends on the segment identity and count. All three lists
        # share both and the same index range for every segment.
        it = iter(build_sampling_policy(items, d, batch_size=53).batch_sampler)
        stream = np.asarray([next(it) for _ in range(100)]).ravel()
        drawn[seed] = {k: stream[(stream >= a) & (stream < a+n)]-a for k, (a, n) in offsets.items()}
    return drawn, focus


def masks(cache, k, arms):
    sup, _ = read_plane(label(cache, k, "supervision_mask"))
    ink, _ = read_plane(label(cache, k, "inklabels"))
    y, x = np.nonzero(sup)
    y0, x0, y1, x1 = y.min(), x.min(), y.max()+1, x.max()+1
    sup = sup[y0:y1, x0:x1].copy()
    ink = ink[y0:y1, x0:x1].copy()

    def seen(items, subset):
        covered = np.zeros_like(sup)
        for j in subset:
            _, i, x, _, ii, xx = items[j].bbox
            covered[max(i-y0, 0):ii-y0, max(x-x0, 0):xx-x0] = True
        return covered & sup

    def result(idx):
        base, appended, fixed = [seen(arm, idx) for arm in arms]
        return np.asarray([[int((base & ~m).sum()), int(m.sum())-int(base.sum()),
                            int((m & ink).sum())-int((base & ink).sum())]
                           for m in [appended, fixed]])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Trusted local villa/vesuvius/src")
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--seeds", type=int, nargs=2, default=(62, 161), metavar=("FIRST", "LAST"))
    a = parser.parse_args()
    prepare(a.cache, list(CATALOG))
    seeds = range(a.seeds[0], a.seeds[1]+1)
    if len(seeds) < 2:
        parser.error("Use two or more seeds")
    with tempfile.TemporaryDirectory() as tmp:
        vendor_modules(a.src, Path(tmp))
        drawn, focus = simulate(Path(tmp), a.cache, a.runs, seeds)
    total = np.zeros((len(seeds), 2, 3), "i8")
    for k in MAIN:
        visit = masks(a.cache, k, focus[k])
        for i, seed in enumerate(seeds):
            total[i] += visit(drawn[seed][k])
        print(k, "done", flush=True)
    with (a.runs/"replay.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "order", "lost", "delta", "deltaInk"])
        for j, method in enumerate(("appended", "in_place")):
            for i, seed in enumerate(seeds):
                writer.writerow([seed, method, *total[i, j]])
            print(method, "median missing", statistics.median(total[:, j, 0].tolist()),
                  "SD of net change", round(statistics.stdev(total[:, j, 1].tolist()), 2),
                  "negative ink changes", int(np.count_nonzero(total[:, j, 2] < 0)))


if __name__ == "__main__":
    main()
