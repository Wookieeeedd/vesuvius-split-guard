"""Read registered Vesuvius Zarr v2 and tifxyz. Compute pooled-cell separation.

Only the aligned 21-plane data at level 2 are supported. Each pooled pixel
may lie anywhere within the rectangle of its 4 x 4 original pixel centres.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from urllib.parse import urlparse

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
import tifffile
import zarr


def read_plane(path):
    """Load the center plane and reject incompatible annotations."""
    path = Path(path)
    attrs = json.loads((path/".zattrs").read_text(encoding="utf-8"))
    src = zarr.open_array(path/"0", mode="r")
    ok = (attrs.get("format") == "aligned-public-level2-zmean4-21slice-v1" and
          attrs.get("source_z_slice") == [13, 97] and
          attrs.get("z_pool") == "21 complete means of 4 source planes" and
          int(attrs.get("annotation_center_channel", -1)) == 10 and
          attrs.get("source_shape_zyx", [None])[0] == 109 and
          attrs.get("source_surface_volume_level") == 2 and
          attrs.get("output_resolution_um_zyx") == [9.596]*3 and
          attrs.get("source_resolution_um_zyx") == [2.399, 9.596, 9.596] and
          src.ndim == 3 and src.shape[0] == 21 and src.dtype == np.uint8 and
          src.shape[1:] == tuple(attrs["source_shape_zyx"][1:]))
    if not ok:
        raise ValueError(f"{path.name} is not the supported aligned 9.596 um representation")
    mask = np.empty(src.shape[1:], bool)
    for i in range(0, mask.shape[0], 128):
        v = src[:, i:i+128, :]
        if v[:10].any() or v[11:].any() or v.max() > 1:
            raise ValueError("This utility requires a binary centre-only label volume")
        mask[i:i+128] = v[10] > 0
    return mask, attrs


def identifiers(attrs):
    """Extract physical scan and segment identities. Matching dimensions do not suffice."""
    uri = urlparse(attrs["source_surface_volume"])
    if uri.scheme != "https" or uri.hostname not in (
            "vesuvius-challenge-open-data.s3.amazonaws.com",
            "vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com"):
        raise ValueError("Unrecognised source scan server")
    path = uri.path.rstrip("/")
    m = re.fullmatch(r"/([^/]+)/segments/([^/]+)/surface-volumes/2\.399um-[^/]+-volume-(\d+)\.zarr", path)
    if not m:
        raise ValueError("Expected a Vesuvius public 2.399 um surface URL")
    return m.groups()


def read_mesh(path, attrs, shape):
    _, segment, scan = identifiers(attrs)
    path = Path(path)
    expected = f"{segment.split('-')[0]}-on-{scan}-2.399um.tifxyz"
    if path.name != expected:
        raise ValueError(f"Expected registered mesh {expected}")
    meta = json.loads((path/"meta.json").read_text(encoding="utf-8"))
    if meta["format"] != "tifxyz" or not np.allclose(meta["scale"], [.05, .05]):
        raise ValueError("Expected one vertex per 20 original pixels")
    mesh = np.stack([tifffile.imread(path/f"{c}.tif") for c in "xyz"], axis=-1)
    if mesh.ndim != 3 or mesh.shape[-1] != 3 or mesh.dtype.kind != "f" or tuple(5*n for n in mesh.shape[:2]) != shape:
        raise ValueError("Incompatible mesh and level-2 label frame")
    return mesh


def expand(mask, patch):
    if patch < 1:
        raise ValueError("Patch side must be positive")
    if patch == 1:
        return mask
    # A supervised location and a forbidden input can share an axis-aligned
    # patch exactly when their Chebyshev distance is at most patch - 1.
    return ndi.maximum_filter(mask, size=2*patch-1, mode="constant", cval=0)


def balls(mesh, y, x):
    """Enclose all bilinear samples in the cell with a conservative 3D ball.

    The vertex step is 20 and the XY pool is 4. Every 4x4 box stays in
    one bilinear cell. Its image lies in the convex hull of its corners.
    """
    if mesh.ndim != 3 or mesh.shape[-1] != 3 or min(mesh.shape[:2]) < 2:
        raise ValueError("Invalid mesh")
    i, j = y // 5, x // 5
    ok = (i >= 0) & (j >= 0) & (i+1 < len(mesh)) & (j+1 < mesh.shape[1])
    i, j = np.clip(i, 0, len(mesh)-2), np.clip(j, 0, mesh.shape[1]-2)
    a, b = (.2*(y % 5)+.075)[:, None], (.2*(x % 5)+.075)[:, None]
    v, vy, vx, vxy = [mesh[i+dy, j+dx].astype("f8") for dy, dx in
                       ((0, 0), (1, 0), (0, 1), (1, 1))]
    for corner in (v, vy, vx, vxy):
        fine = ((corner > 0) & np.isfinite(corner)).all(1)
        ok &= fine
        corner[~fine] = 0
    cy, cx, cross = vy-v, vx-v, vxy-vx-vy+v
    centre = v + a*cy + b*cx + a*b*cross
    sy = .075 * (cy + b*cross)
    sx = .075 * (cx + a*cross)
    sxy = .075**2 * cross
    r2 = np.maximum.reduce([np.square(sy*dy + sx*dx + sxy*(dy*dx)).sum(1)
                            for dy in (-1, 1) for dx in (-1, 1)])
    return centre, np.sqrt(r2), ok


class Protected:
    """Exact sphere test with a tree for the broad search."""
    def __init__(self, mesh, mask, radius, workers):
        if not np.isfinite(radius) or radius <= 0 or mask.dtype != bool or not np.any(mask):
            raise ValueError("Require a positive radius and a nonempty boolean validation region")
        centres, spread, ok = balls(mesh, *np.nonzero(mask))
        if not ok.all():
            raise ValueError(f"Cannot locate {int((~ok).sum())} protected positions")
        self.tree = cKDTree(centres)
        self.centres, self.spread = centres, spread
        self.max_spread = float(spread.max())
        self.radius = float(radius)
        self.workers = workers
        self.low, self.high = centres.min(0), centres.max(0)

    def rejected(self, pts, ext):
        limit = self.radius + ext + 1e-7
        broad = limit + self.max_spread
        active = ((pts >= self.low-broad[:, None]) &
                  (pts <= self.high+broad[:, None])).all(1)
        out = np.zeros(len(pts), bool)
        if not active.any():
            return out
        # The nearest centre need not have the largest envelope. Check every
        # possible second neighbour when the nearest alone cannot decide.
        ii = np.flatnonzero(active)
        dist, nb = self.tree.query(pts[ii], workers=self.workers,
                                   distance_upper_bound=float(broad[ii].max())+1e-7)
        near = dist <= broad[ii]
        idx, match = ii[near], nb[near]
        out[idx] = dist[near] <= limit[idx] + self.spread[match]
        for j in idx[~out[idx]]:
            alt = self.tree.query_ball_point(pts[j], broad[j]+1e-7)
            d = self.centres[alt] - pts[j]
            out[j] = np.any(np.square(d).sum(1) <= (limit[j]+self.spread[alt])**2)
        return out


def footprint_flags(sup, mesh, target, test_mesh, *, side=128, radius=80., workers=2):
    if workers < 1:
        raise ValueError("The number of workers must be positive")
    if (sup.dtype != bool or not sup.any() or side < 1 or side > min(sup.shape)):
        raise ValueError("Expected supervision and a valid tile size")
    protected = Protected(test_mesh, target, radius, workers)
    explore = expand(sup, side)
    flags = np.zeros_like(sup)
    near = unknown = 0
    max_train = 0.
    for i in range(0, len(sup), 48):
        y, x = np.nonzero(explore[i:i+48])
        if not len(y):
            continue
        y += i
        p, r, ok = balls(mesh, y, x)
        unknown += int((~ok).sum())
        if ok.any():
            max_train = max(max_train, float(r[ok].max()))
            hit = protected.rejected(p[ok], r[ok])
            near += int(hit.sum())
            flags[y[ok], x[ok]] = hit
        flags[y[~ok], x[~ok]] = True
    stats = dict(near=near, unknown=unknown, checked=int(explore.sum()),
                 protected=int(target.sum()), radius=radius,
                 training_max_extent=max_train, validation_max_extent=protected.max_spread)
    return flags, stats
