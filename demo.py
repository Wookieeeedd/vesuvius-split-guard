"""Reproduce the paired coverage comparison. No model training or generated labels."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import gc
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time

import numpy as np

from ct_check import coverage
from public_data import CATALOG, MAIN, label, mesh, prepare
from split_guard import area, counts, read_plane, select


@dataclass(frozen=True)
class Patch:
    """Standalone subset. In Villa, pass the real Patch objects to select()."""
    segment: object
    bbox: tuple
    is_validation: bool = False
    is_unlabeled: bool = False

    @property
    def supervision_mask_override(self):
        return self.segment.validation_mask if self.is_validation else None

    @property
    def supervision_mask(self):
        return self.supervision_mask_override or self.segment.supervision_mask


def discover(case, sp, vp, sup, val):
    """Match flat patch discovery for disjoint masks, scale 0, stride 32 and min coverage 0."""
    if val is not None and (val.shape != sup.shape or np.any(sup & val)):
        raise ValueError("This example requires aligned disjoint masks")
    segment = SimpleNamespace(segment_name=case, scale=0, patch_size=(17, 128, 128),
                              data_config=SimpleNamespace(mode="flat"), supervision_mask=sp,
                              validation_mask=vp)
    train, held = [], []
    y, x = np.nonzero(sup if val is None else sup | val)
    used = np.zeros((sup.shape[0]//32+1, sup.shape[1]//32+1), bool)
    used[y//32, x//32] = True
    for i, j in (np.argwhere(used)*32).tolist():
        box = (2, i, j, 19, i+128, j+128)
        idx = np.s_[i:i+128, j:j+128]
        if sup[idx].any():
            train.append(Patch(segment, box))
        if val is not None and val[idx].any():
            held.append(Patch(segment, box, True))
    return train, held


def original(root, key):
    desc = CATALOG[key]
    sp = label(root, key, "supervision_mask")
    sup, _ = read_plane(sp)
    vp = val = None
    if key == desc["protect"]:
        vp = label(root, key, "validation_mask")
        val, _ = read_plane(vp)
    return discover(desc["case"], sp, vp, sup, val)


def boxes_sha(items):
    return hashlib.sha256(np.asarray([p.bbox for p in items], dtype="<i4").tobytes()).hexdigest()


def write_boxes(path, plans):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "role", "z0", "y0", "x0", "z1", "y1", "x1"])
        for role, boxes in plans.items():
            for p in boxes:
                writer.writerow([p.segment.segment_name, role, *p.bbox])


def write_training(path, patches):
    """Write the repaired list on its own. Never mix in validation or another policy."""
    patches = list(patches)
    if any(p.is_validation or p.is_unlabeled for p in patches):
        raise ValueError("Expected labelled training crops only")
    if len({p.bbox for p in patches}) != len(patches):
        raise ValueError("Repeated training coordinates")
    if len({p.segment.segment_name for p in patches}) > 1:
        raise ValueError("Expected a single training surface")
    write_boxes(path, {"matched": patches})


def compare(root, key, out, *, grid=1, context=False, workers=2, ct=False):
    ref = CATALOG[key]["protect"]
    training, held = original(root, key)
    protected = (held if key == ref else original(root, ref)[1]) if context else None
    sp = label(root, key, "supervision_mask")
    vp = label(root, ref, "validation_mask")
    start = time.perf_counter()
    plans, report = select(training+held, sp, mesh(root, key), vp, mesh(root, ref),
                           context=protected, workers=workers, grid=grid)
    seconds = time.perf_counter()-start
    # Read ink only after the geometric decisions. Check every retained role.
    sup, _ = read_plane(sp)
    ink, _ = read_plane(label(root, key, "inklabels"))
    sets = {"original": training}
    for method, entries in plans.items():
        fixed = [p for p in entries if p.is_validation]
        if len(held) != len(fixed) or any(x is not y for x, y in zip(held, fixed)):
            raise ValueError("Validation list changed")
        sets[method] = [p for p in entries if not p.is_validation]
    if len(sets["matched"]) != len(sets["drop"]):
        raise ValueError("Mismatched budget")
    original_boxes = {p.bbox for p in training}
    stats = {}
    base = counts(sets["drop"], sup.shape) > 0
    base &= sup
    for name, items in sets.items():
        unique = {p.bbox for p in items}
        freq = counts(items, sup.shape)
        seen = (freq > 0) & sup
        if len(unique) != len(items) or (base & ~seen).any():
            raise ValueError("Duplicate boxes or lost supervision")
        stats[name] = dict(crops=len(items), labels=int(seen.sum()), ink=int((seen & ink).sum()),
                           occurrences=int(freq[sup].sum(dtype="i8")), new=len(unique-original_boxes),
                           boxes=boxes_sha(items))
        del freq
    gained = (counts(sets["matched"], sup.shape)>0) & sup & ~base
    entries = dict(case=key, reference=ref, validation=len(held), val_boxes=boxes_sha(held),
                   protected=report["protection"]["protected"], rejected=report["rejected"],
                   recoverable=report["recoverable"], **stats, gain=int(gained.sum()),
                   gain_ink=int((gained & ink).sum()), elapsed_s=round(seconds, 4))
    if ct:
        entries["ct"] = coverage(root, key, gained, ink)
    out.mkdir(parents=True, exist_ok=True)
    write_boxes(out/(key+".csv"), dict(**sets, validation=held))
    write_training(out/(key+".training.csv"), sets["matched"])
    (out/(key+".json")).write_text(json.dumps(entries, indent=2)+"\n", encoding="utf-8")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[*CATALOG, "main", "extra", "all"], default="814")
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--fetch", action="store_true", help="Download missing public data")
    parser.add_argument("--ct", action="store_true", help="Check all gains against real CT")
    parser.add_argument("--grid", choices=[1, 32], type=int, default=1)
    parser.add_argument("--context", action="store_true", help="Also exclude validation input context")
    parser.add_argument("--check", action="store_true", help="Compare with pinned Villa lists")
    a = parser.parse_args()
    if (a.ct or a.check) and (a.context or a.grid != 1):
        parser.error("--ct and --check apply to the primary comparison")
    batch = {"all": list(CATALOG), "main": list(MAIN), "extra": [k for k in CATALOG if k not in MAIN]}
    keys = batch.get(a.case, [a.case])
    n, size = prepare(a.cache, keys, download=a.fetch, ct=a.ct)
    print(f"Checked {n} files, {size/1e6:.2f} MB")
    expected = {}
    if a.check:
        expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    summary = []
    for key in keys:
        d = compare(a.cache, key, a.out, workers=a.workers, grid=a.grid, context=a.context, ct=a.ct)
        if a.check:
            check = dict(expected[key])
            if not a.ct:
                check.pop("ct")
            actual = {k: v for k, v in d.items() if k != "elapsed_s"}
            if check != actual:
                raise RuntimeError(f"Mismatch on {key}: {[k for k in check if check[k]!=actual.get(k)]}")
        summary.append(d)
        print(f"{key:18} {d['original']['crops']:5} -> {d['matched']['crops']:5} training,"
              f" {d['validation']:4} validation | {d['drop']['labels']} -> {d['matched']['labels']}"
              f" unique supervised (+{d['gain']}, including {d['gain_ink']} ink), {d['elapsed_s']:.2f}s")
        print("  Repaired training list", a.out/(key+".training.csv"))
        if a.ct and d["gain"]:
            print("  CT", d["ct"])
        gc.collect()
    if a.case in ("main", "all") and a.grid == 1 and not a.context:
        from main_lists import rebuild, TRAIN, VALID
        train, valid = rebuild(a.out)
        print("Complete primary training list", a.out/TRAIN, len(train), "including replacements")
        print("Separate primary validation list", a.out/VALID, len(valid))
    print("Sum across chart lists |", sum(d["gain"] for d in summary), "gained,",
          sum(d["gain_ink"] for d in summary), "ink.", "Lists verified." if a.check else "")


if __name__ == "__main__":
    main()
