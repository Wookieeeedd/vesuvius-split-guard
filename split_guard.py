"""Repair a Villa flat training list. Keep the validation list separate and unchanged."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

from pooled_geometry import footprint_flags, identifiers, read_mesh, read_plane


def filter_list(entries, flags, supervised, train_case, side):
    """Use a separate call for each training segment. Ignore only validation boxes."""
    kept = []
    dropped = []
    for item in entries:
        if item.is_validation:
            kept.append(item)
            continue
        if item.is_unlabeled or item.segment.segment_name != train_case:
            raise ValueError("Check each fully supervised segment separately")
        _, y, x, _, yy, xx = item.bbox
        if yy-y != side or xx-x != side or x < 0 or y < 0:
            raise ValueError("Unexpected patch extent")
        if not supervised[y:yy, x:xx].any():
            raise ValueError("Stale training list or mismatched supervision")
        if flags[y:yy, x:xx].any():
            dropped.append(item)
        else:
            kept.append(item)
    return kept, dropped


def area(item):
    _, y, x, _, yy, xx = item.bbox
    return np.s_[y:yy, x:xx]


def counts(entries, shape):
    n = np.zeros(shape, np.int32)
    for p in entries:
        if not p.is_validation:
            n[area(p)] += 1
    return n


def window_sum(a, size):
    """Output at (y,x) is the sum for a square *beginning* at (y,x)."""
    h, w = a.shape
    if not 1 <= size <= min(h, w) or a.dtype != bool:
        raise ValueError("Invalid binary mask or side")
    d = np.zeros((h+1, w+1), np.int32)
    np.cumsum(a, dtype=np.int32, axis=1, out=d[1:, 1:])
    np.cumsum(d, dtype=np.int32, axis=0, out=d)
    out = d[size:, size:] - d[:-size, size:]
    out -= d[size:, :-size]
    out += d[:-size, :-size]
    return out


def restore(supervised, blocked, kept, side, budget, *, grid=1):
    """Greedy maximum unique coverage of residual support, with stable YX ties.

    Return (proposals, ceiling). Each proposal is a legal (y, x, gain).
    The ceiling ignores the budget. New squares must fit in the frame.
    """
    if grid < 1 or budget < 0 or side < 1 or side > min(supervised.shape):
        raise ValueError("Bad grid, budget or side")
    if supervised.dtype != bool or blocked.dtype != bool or supervised.shape != blocked.shape:
        raise ValueError("Need equal-shaped boolean arrays")
    remaining = supervised & (counts(kept, supervised.shape) == 0) & ~blocked
    ys, xs = np.nonzero(remaining)
    if not ys.size:
        return [], 0
    y0, x0 = max(0, int(ys.min()) - side+1), max(0, int(xs.min()) - side+1)
    y1 = min(len(remaining), int(ys.max()) + side)
    x1 = min(remaining.shape[1], int(xs.max()) + side)
    region = np.s_[y0:y1, x0:x1]
    rest = remaining[region]
    legal = window_sum(blocked[region], side) == 0
    if grid != 1:
        legal[(np.arange(len(legal))+y0) % grid != 0, :] = False
        legal[:, (np.arange(legal.shape[1])+x0) % grid != 0] = False
    # A pixel is reachable iff some legal start is in its preceding side-square.
    valid = np.zeros_like(rest)
    valid[:legal.shape[0], :legal.shape[1]] = legal
    reach = maximum_filter(valid, size=side, origin=(side-1)//2, mode="constant", cval=0)
    rest &= reach
    ceiling = int(rest.sum())
    if not ceiling or not budget:
        return [], ceiling
    values = window_sum(rest, side)
    values[~legal] = 0
    proposals = []
    for _ in range(budget):
        i, j = map(int, np.unravel_index(values.argmax(), values.shape))
        gain = int(values[i, j])
        if gain == 0:
            break
        proposals.append((y0+i, x0+j, gain))
        rest[i:i+side, j:j+side] = False
        # Only intersecting windows have changed marginal coverage.
        r, c = max(0, i-side+1), max(0, j-side+1)
        a, b = min(i+side, len(values)), min(j+side, values.shape[1])
        new = window_sum(rest[r:a+side-1, c:b+side-1], side)
        new[~legal[r:a, c:b]] = 0
        values[r:a, c:b] = new
    return proposals, ceiling


def exchanges(original, new, mask):
    """Trade redundant views for new views, preserving every already covered label."""
    freq = counts(original, mask.shape)
    order = sorted((i for i, p in enumerate(original) if not p.is_validation),
                   key=lambda j: (int(mask[area(original[j])].sum()), original[j].bbox))
    removed = set()
    for item in new:
        freq[area(item)] += 1
        for i in order:
            if i in removed:
                continue
            idx = area(original[i])
            if not np.any(mask[idx] & (freq[idx] < 2)):
                freq[idx] -= 1
                removed.add(i)
                break
        else:
            break
    return removed


def repack(entries, flags, sup, name, side=128, *, grid=1):
    """Create three lists. Only the returned 'matched' list trades existing windows."""
    entries = list(entries)
    kept, rejected = filter_list(entries, flags, sup, name, side)
    proposed, ceiling = restore(sup, flags, kept, side, len(rejected), grid=grid)
    additions = []
    for prior, (y, x, gain) in zip(rejected, proposed):
        z, _, _, zz, _, _ = prior.bbox
        additions.append(replace(prior, bbox=(z, y, x, zz, y+side, x+side)))
    removed = exchanges(kept, additions, sup) if additions else set()
    matched = [x for i, x in enumerate(kept) if i not in removed] + additions[:len(removed)]
    result = dict(drop=kept, matched=matched, add=kept+additions)
    return result, dict(rejected=len(rejected), recoverable=ceiling, proposed=proposed,
                        retired=sorted(kept[i].bbox for i in removed))


def require_mask_split(patch):
    """Never use this within-scan operation to relax a whole-scroll holdout."""
    segment = patch.segment
    source = getattr(segment, "source", None)
    datasets = getattr(segment.data_config, "datasets", ())
    if any(getattr(d, "split", "train") != "train" for d in (source, *datasets)):
        raise ValueError("Keep Villa's whole-scroll isolation for held-out datasets")


def checked_inputs(entries, supervision, train_mesh, validation, val_mesh):
    for patch in entries:
        require_mask_split(patch)
    if not Path(supervision).name.endswith("_supervision_mask.zarr"):
        raise ValueError("Expected a supervision mask")
    if not Path(validation).name.endswith("_validation_mask.zarr"):
        raise ValueError("Expected a validation mask")
    sup, st = read_plane(supervision)
    target, vt = read_plane(validation)
    if identifiers(st)[::2] != identifiers(vt)[::2]:
        raise ValueError("Different scan frames")
    if (Path(supervision).name != st["case"] + "_supervision_mask.zarr" or
            Path(validation).name != vt["case"] + "_validation_mask.zarr"):
        raise ValueError("Case identifier does not match mask filename")
    if st["case"] == vt["case"] and np.any(sup & target):
        raise ValueError("Resolve same-case supervision and validation label overlap first")
    first = None
    seen = set()
    for p in entries:
        if p.is_validation:
            if (not p.supervision_mask or p.is_unlabeled or
                    Path(p.supervision_mask).resolve() != Path(validation).resolve() or
                    p.segment.segment_name != vt["case"]):
                raise ValueError("Unexpected validation list")
            continue
        if first is None:
            first = p.segment
        z, y, x, dz, yy, xx = p.bbox
        if (p.segment is not first or p.segment.segment_name != st["case"] or
                p.segment.scale != 0 or tuple(p.segment.patch_size) != (17, 128, 128) or
                p.segment.data_config.mode != "flat" or p.is_unlabeled or
                getattr(p, "exclude_validation_mask", False) or
                p.supervision_mask_override is not None or not p.supervision_mask or
                Path(p.supervision_mask).resolve() != Path(supervision).resolve() or
                z != 2 or dz != 19 or min(x, y) < 0 or yy-y != 128 or xx-x != 128 or
                p.bbox in seen or not sup[area(p)].any()):
            raise ValueError("Need distinct original 17x128x128 flat crops from one matching segment")
        if (p.segment.validation_mask is not None and
                Path(p.segment.validation_mask).resolve() != Path(validation).resolve()):
            raise ValueError("Another validation mask is attached. Resolve all protections jointly.")
        seen.add(p.bbox)
    if first is None:
        raise ValueError("Empty training list")
    return sup, read_mesh(train_mesh, st, sup.shape), target, read_mesh(val_mesh, vt, target.shape), st["case"]


def select(entries, supervision, train_mesh, validation, val_mesh, *, radius=80.,
           workers=2, grid=1, context=None):
    """Return original safe crops, an equal-count repair and a preserve-all option."""
    entries = list(entries)
    sup, mesh, target, tm, name = checked_inputs(entries, supervision, train_mesh,
                                                 validation, val_mesh)
    if context is not None:
        areas = np.zeros_like(target)
        for p in context:
            require_mask_split(p)
            z, i, j, zz, ii, jj = p.bbox
            if (not p.is_validation or not p.supervision_mask or p.is_unlabeled or
                    Path(p.supervision_mask).resolve() != Path(validation).resolve() or
                    z != 2 or zz != 19 or min(i, j) < 0 or ii-i != 128 or jj-j != 128):
                raise ValueError("Mismatched validation context patch")
            areas[area(p)] = True
        if np.any(target & ~areas):
            raise ValueError("Validation list misses labelled points")
        target = areas
    blocked, record = footprint_flags(sup, mesh, target, tm, radius=radius, workers=workers)
    results, info = repack(entries, blocked, sup, name, grid=grid)
    info["protection"] = record
    return results, info
