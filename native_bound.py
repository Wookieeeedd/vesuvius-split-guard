"""Optional test of the additional 4x4 sites from a local Villa CPU reader."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import numpy as np

from demo import boxes_sha, original, write_boxes
from pooled_geometry import Protected, balls, expand, read_plane
from public_data import CATALOG, MAIN, mesh, prepare, label
from split_guard import checked_inputs, counts, repack


def enlarge(surface, xyz, y, x):
    centres, radii, valid = balls(xyz, y, x)
    offsets = np.arange(4, dtype="f")/20
    a = np.r_[np.repeat(offsets, 4), np.float32(.075)].astype("d")
    b = np.r_[np.tile(offsets, 4), np.float32(.075)].astype("d")
    for start in range(0, len(y), 16384):
        part = slice(start, start+16384)
        row = (y[part, None]*.2+a).astype("f")
        col = (x[part, None]*.2+b).astype("f")
        for mode in ("linear", "bicubic"):
            pts, ok = surface.points_at(row, col, interpolation=mode)
            good = ok.all(1) & np.isfinite(pts).all((1, 2))
            valid[part] &= good
            dist = np.linalg.norm(pts-centres[part, None], axis=2)
            radii[part] = np.maximum(radii[part], np.where(good, dist.max(1), 0.))
    return centres, radii, valid


def native_plans(entries, sp, train_mesh, vp, val_mesh, *, workers=2):
    """Same within-scan constraints as select(), with measured finite-site bounds.

    Supply a single training segment and a single validation mask. Keep the
    validation list separately. No context or other discovery modes here.
    """
    from vc_reader import tifxyz
    entries = list(entries)
    sup, xyz, target, tm, name = checked_inputs(entries, sp, train_mesh, vp, val_mesh)
    surf = tifxyz.read(str(train_mesh))
    ref = surf if Path(val_mesh) == Path(train_mesh) else tifxyz.read(str(val_mesh))
    protected = Protected(tm, target, 80., workers)
    centres, extent, valid = enlarge(ref, tm, *np.nonzero(target))
    if not valid.all() or not np.array_equal(centres, protected.centres):
        raise ValueError("An unknown protected sample prevents this test")
    protected.spread = extent
    protected.max_spread = float(extent.max())
    allowed = expand(sup, 128)
    exclude = np.zeros_like(allowed)
    for start in range(0, len(allowed), 48):
        i, j = np.nonzero(allowed[start:start+48])
        if not len(i):
            continue
        i += start
        c, r, ok = enlarge(surf, xyz, i, j)
        exclude[i[~ok], j[~ok]] = True
        exclude[i[ok], j[ok]] = protected.rejected(c[ok], r[ok])
    return repack(entries, exclude, sup, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("native_runs"))
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.cache, MAIN)
    for case in MAIN:
        now = time.monotonic()
        protect = CATALOG[case]["protect"]
        train, val = original(args.cache, case)
        sp = label(args.cache, case, "supervision_mask")
        vp = label(args.cache, protect, "validation_mask")
        plans, _ = native_plans(train, sp, mesh(args.cache, case), vp, mesh(args.cache, protect))
        if any(p.is_validation for items in plans.values() for p in items):
            raise ValueError("Unexpected validation role")
        write_boxes(args.out/(case+".csv"), dict(**plans, validation=val))
        sup, _ = read_plane(sp)
        ink, _ = read_plane(label(args.cache, case, "inklabels"))
        seen = [(counts(plans[r], sup.shape)>0) & sup for r in ("drop", "matched")]
        gain = seen[1] & ~seen[0]
        if (seen[0] & ~seen[1]).any() or len(plans["drop"]) != len(plans["matched"]):
            raise ValueError("Lost coverage or unequal budgets")
        print(case, len(plans["matched"]), int(gain.sum()), int((gain & ink).sum()),
              boxes_sha(plans["matched"]), round(time.monotonic()-now, 2))


if __name__ == "__main__":
    main()
