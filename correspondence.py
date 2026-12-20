"""Independent check of physically close training and validation positions on PHerc. 1667."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from pooled_geometry import balls, read_mesh, read_plane
from public_data import CATALOG, S3, fetch, label, mesh, prepare

TEST, TRAIN = "1667", "pherc1667-w028"


def positions(root, k, field):
    support, attrs = read_plane(label(root, k, field))
    grid = read_mesh(mesh(root, k), attrs, support.shape)
    points = np.argwhere(support)
    xyz, _, ok = balls(grid, *points.T)
    if not ok.all():
        raise ValueError(f"{k} missing {int((~ok).sum())} coordinates")
    return points, xyz


def profiles(root, k, coords, manifest, download):
    """Use the surrounding 9x9 source neighbourhood in every pooled plane."""
    data = CATALOG[k]
    folder = root/"ct"/data["case"]
    for part, checksum in manifest.items():
        dest = folder/part
        if not dest.resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid destination")
        if not download and not dest.is_file():
            raise FileNotFoundError(f"{dest} missing. Re-run with --fetch")
        fetch((S3+data["surface"]+part, dest, checksum))
    y, x = coords.T
    i, j = (coords.min(0)-4)//128
    ii, jj = (coords.max(0)+4)//128+1
    stack = np.zeros((17, (ii-i)*128, (jj-j)*128), "u1")
    for part in manifest:
        if part == ".zarray":
            continue
        _, r, c = map(int, part.split("/"))
        v = (r-i)*128
        u = (c-j)*128
        a = np.fromfile(folder/part, "u1").reshape(109, 128, 128)
        stack[:, v:v+128, u:u+128] = np.rint(a[21:89].reshape(17, 4, 128, 128).mean(1))
    for dy in (-4, 4):
        for dx in (-4, 4):
            needed = set(zip((y+dy)//128, (x+dx)//128))
            if any(f"0/{r}/{c}" not in manifest for r, c in needed):
                raise ValueError("Unexpected CT footprint")
    loc = y-i*128, x-j*128
    raw = stack[:, loc[0], loc[1]].T.copy()
    good = np.ones(len(y), bool)
    fine = np.empty(raw.shape, "f")
    for z, image in enumerate(stack):
        good &= ndimage.minimum_filter(image, size=9)[loc] != 0
        fine[:, z] = raw[:, z] - ndimage.uniform_filter(image.astype("f"), size=9)[loc]
    ink, _ = read_plane(label(root, k, "inklabels"))
    return raw, fine, good, ink[y, x]


def unit(a):
    a = a.astype("f8")
    a -= a.mean()
    return a / np.sqrt(np.square(a).sum())


def test(root, download, output):
    prepare(root, [TRAIN], download=download)
    target, a = positions(root, TEST, "validation_mask")
    other, b = positions(root, TRAIN, "supervision_mask")
    dist, nb = cKDTree(b).query(a, k=2, distance_upper_bound=4.000001, workers=2)
    close = dist[:, 0] <= 4.
    nearest = nb[close, 0]
    ties = int(np.sum(np.diff(dist[close], axis=1) < 1e-10))
    print("Targets, reference, within four voxels, ties:", len(a), len(b), len(nearest), ties)
    manifest = json.loads(Path(__file__).with_name("near.json").read_text(encoding="utf-8"))
    yx = target[close]
    u, r, ok, lab = profiles(root, TEST, yx, manifest[TEST], download)
    v, s, ok2, ink = profiles(root, TRAIN, other[nearest], manifest[TRAIN], download)
    keep = ok & ok2
    x, y = unit(u[keep]), unit(v[keep])
    a, b = unit(r[keep]), unit(s[keep])
    p, q = lab[keep], ink[keep]
    identity = np.arange(len(p))
    print("Nonempty pairs, distinct partners, byte-identical profiles:",
          len(p), len(np.unique(nearest[keep])), int(np.sum(np.all(u[keep] == v[keep], axis=1))))
    blocks = yx[keep]//64
    key = blocks[:, 0]*1000+blocks[:, 1]
    groups = [np.flatnonzero(key == code) for code in np.unique(key)]
    rng = np.random.default_rng(20261220)
    rows = []
    for trial in range(101):
        idx = identity.copy()
        for g in groups:
            if trial == 1:
                idx[g] = np.roll(g, len(g)//2)
            elif trial > 1:
                idx[g] = rng.permutation(g)
        partner = q[idx]
        fine = b[idx]
        rec = dict(test="paired" if trial == 0 else "roll" if trial == 1 else f"shuffle{trial-1}",
                   n=len(p), blocks=len(groups), unchanged=int(np.sum(idx == identity)),
                   raw=float(np.sum(x*y[idx])), residual=float(np.sum(a*fine)),
                   reversed=float(np.sum(a*fine[:, ::-1])),
                   dice=float(2*np.sum(p & partner)/(np.sum(p)+np.sum(partner))))
        rows.append(rec)
        if trial < 2:
            print(rec)
    for var in ("raw", "residual", "reversed", "dice"):
        print("Shuffled", var, "min/median/max", np.quantile([r[var] for r in rows[2:]], [0, .5, 1]))
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("correspondence.csv"))
    args = ap.parse_args()
    test(args.cache, args.fetch, args.out)
