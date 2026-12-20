"""CT-only nearest-neighbour stress test for a known overlap on two public charts.

This is an audit of validation integrity. The classifier is intentionally
simple and has no access to geometry or other chart identity during matching.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from pooled_geometry import balls, read_mesh, read_plane
from probe import check_data, load_blocks, read_lists, write_csv
from public_data import label, mesh, prepare

QUERY, BANK = "1667", "pherc1667-w028"
ROLES = ("original", "drop", "matched", "unthinned")
SALT = 20261220


def coordinates(cache, runs, key):
    """Use only CT neighbourhoods that occur in a real window of the tested list."""
    test = key == QUERY
    lists = read_lists(runs, key)
    data, attrs = read_plane(label(cache, key, "validation_mask" if test else "supervision_mask"))
    grid = read_mesh(mesh(cache, key), attrs, data.shape)
    tally = {"labelled": int(data.sum())}
    if test:
        i, j = np.nonzero(data)
        data[i[(i % 8 != 4) | (j % 8 != 4)], j[(i % 8 != 4) | (j % 8 != 4)]] = False
        tally["grid"] = int(data.sum())
    flags = np.zeros(data.shape, np.uint8)
    for code, role in enumerate(["validation"] if test else ROLES[:3]):
        for z, i, j, zz, ii, jj in lists[role]:
            if (z, zz, ii-i, jj-j) != (2, 19, 128, 128):
                raise ValueError("Unexpected window")
            flags[i+4:min(ii, data.shape[0])-4, j+4:min(jj, data.shape[1])-4] |= 1 << code
        tally[role+"_inside"] = int((data & ((flags & (1 << code)) != 0)).sum())
    y, x = np.nonzero(data & (flags != 0))
    n, m = np.array(data.shape)
    tally["inside_union"] = len(y)
    del data
    volume = np.zeros((n, m, 17), "u1")
    for (i, j), (signal, _) in load_blocks(cache, key).items():
        view = volume[i*128:i*128+128, j*128:j*128+128]
        view[...] = signal[2:19, :view.shape[0], :view.shape[1]].transpose(1, 2, 0)
    good = ndimage.minimum_filter((volume != 0).all(axis=2), size=9, mode="constant")
    use = good[y, x]
    y, x = y[use], x[use]
    tally["full_CT"] = len(y)
    xyz, _, ok = balls(grid, y, x)
    y, x, xyz = y[ok], x[ok], xyz[ok]
    tally["projectable"] = len(y)
    points = np.column_stack((y, x))
    return points, xyz, flags[y, x], volume, tally


def describe(image, yx, dtype="f"):
    win = np.lib.stride_tricks.sliding_window_view(image, (9, 9), axis=(0, 1))
    w = win[yx[:, 0]-4, yx[:, 1]-4].astype(dtype)
    w -= w.mean((2, 3), keepdims=True)
    flat = w.reshape(len(yx), 17*81)
    lengths = np.linalg.norm(flat, axis=1)
    return flat / np.where(lengths > 0, lengths, 1)[:, None], lengths > 0


def indices(raw):
    eligible = (raw[:, None] & (1 << np.arange(3))) != 0
    size = int(eligible.sum(0).min())
    if size == 0:
        raise ValueError("No complete bank")
    chosen = np.column_stack((eligible, eligible[:, 0]))
    order = np.random.default_rng(SALT).permutation(len(raw))
    for j in range(3):
        chosen[order[eligible[order, j]][size:], j] = False
    return chosen


def update(correlation, eligible, offset, best, chosen):
    """The bank arrives in ascending spatial order. Resolve ties by first occurrence."""
    row = np.arange(len(correlation))
    for j, keep in enumerate(eligible.T):
        if not keep.any():
            continue
        scores = correlation if keep.all() else np.where(keep, correlation, -np.inf)
        ix = np.argmax(scores, axis=1)
        value = scores[row, ix]
        better = value > best[:, j]
        chosen[better, j] = ix[better]+offset
        best[better, j] = value[better]


def lookup(query, points, data, membership, output, batch=8192):
    """Stream the bank once. Use exhaustive float32 comparisons in both depth orders."""
    other = query.reshape(len(query), 17, 81)[:, ::-1].reshape(query.shape)
    vectors = np.ascontiguousarray(np.vstack([query, other]))
    best = np.full((len(vectors), len(ROLES)), -np.inf, np.float32)
    idx = np.full(best.shape, -1, int)
    start = time.monotonic()
    cursor = 0
    if output.exists():
        with np.load(output) as saved:
            cursor = int(saved["cursor"])
            best[...] = saved["best"]
            idx[...] = saved["idx"]
    for first in range(cursor, len(points), batch):
        sl = slice(first, first+batch)
        bank, nz = describe(data, points[sl])
        if not nz.all():
            raise ValueError("A constant patch requires a new eligible union")
        for i in range(0, len(vectors), 1024):
            q = slice(i, i+1024)
            r = vectors[q] @ bank.T
            update(r, membership[sl], first, best[q], idx[q])
        if (first//batch) % 8 == 7 or first+batch >= len(points):
            end = min(first+batch, len(points))
            temp = output.with_suffix(".tmp")
            with temp.open("wb") as file:
                np.savez(file, best=best, idx=idx, cursor=end)
            temp.replace(output)
            print("Visited", end, "/", len(points), round(time.monotonic()-start, 2), "s")
    if idx.min() < 0 or not membership[idx, np.arange(len(ROLES))].all():
        raise ValueError("Invalid bank lookup")
    return idx.reshape(2, len(query), -1), best.reshape(2, len(query), -1)


def dice(y, q):
    size = int(y.sum()+q.sum())
    return float(2*(y & q).sum()/size) if size else None


def assess(y, q, d, similarity, positions):
    """Preserve local prevalence by shuffling separately inside each query block."""
    size, pos = len(y), int(y.sum())
    tp, fp = int(np.sum(y & q)), int(np.sum(~y & q))
    tile = positions//64
    _, groups = np.unique(tile, axis=0, return_inverse=True)
    parts = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    rng = np.random.default_rng(SALT)
    shuffled = []
    for _ in range(99):
        alt = q.copy()
        for g in parts:
            alt[g] = q[rng.permutation(g)]
        shuffled.append(dice(y, alt))
    return dict(n=size, positive=pos, blocks=len(parts), within4=int((d <= 4).sum()),
                within80=int((d <= 80).sum()), mean_sim=float(similarity.mean()),
                median_sim=float(np.median(similarity)), tp=tp, fp=fp, fn=pos-tp,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/pos,
                fpr=fp/(size-pos), balanced=.5*(tp/pos+1-fp/(size-pos)), dice=dice(y, q),
                shuffle_median=float(np.median(shuffled)), shuffle_max=max(shuffled))

def run(cache, runs, output, download):
    import hashlib
    output.mkdir(exist_ok=True, parents=True)
    prepare(cache, [BANK, QUERY], ct=True, download=download)
    for key in (QUERY, BANK):
        check_data(cache, key, download)
    q, a, _, view, qlog = coordinates(cache, runs, QUERY)
    vectors, valid = describe(view, q)
    if not valid.all():
        raise ValueError("Constant query descriptor")
    del view
    train, b, roles, data, tlog = coordinates(cache, runs, BANK)
    eligible = indices(roles)
    near = cKDTree(b[eligible[:, 3]]).query(a, workers=2)[0] <= 4.
    info = dict(queries=qlog, training=tlog,
                eligible=[int(((roles & (1 << i)) != 0).sum()) for i in range(3)],
                active=eligible.sum(0).tolist(), near=int(near.sum()))
    info["key"] = hashlib.sha256(Path(__file__).read_bytes()+q.tobytes()+vectors.tobytes()+
                                 train.tobytes()+eligible.tobytes()).hexdigest()
    note = output/"inputs.json"
    if note.exists() and json.loads(note.read_text("utf-8")) != info:
        raise ValueError("Changed inputs or code. Use another output directory")
    if (output/"scores.npz").exists() and not note.exists():
        raise ValueError("Missing state file. Use another output directory")
    note.write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(info)
    idx, best = lookup(vectors, train, data, eligible, output/"scores.npz")
    # No label signs have been read by this test before all CT matches are fixed.
    y = read_plane(label(cache, QUERY, "inklabels"))[0][tuple(q.T)]
    z = read_plane(label(cache, BANK, "inklabels"))[0][tuple(train.T)]
    result = []
    for order, tag in enumerate(("direct", "reversed")):
        for i, role in enumerate(ROLES):
            choice = idx[order, :, i]
            distances = np.linalg.norm(a-b[choice], axis=1)
            for name, mask in (("all", np.ones(len(y), bool)), ("near", near), ("far", ~near)):
                scores = assess(y[mask], z[choice[mask]], distances[mask],
                                best[order, mask, i], q[mask])
                result.append(dict(order=tag, role=role, group=name, **scores))
                if name == "all":
                    print(tag, role, scores["within4"], scores["within80"], scores["dice"])
    write_csv(output/"audit.csv", result)
    if any(r["within80"] for r in result if r["role"] in ("matched", "drop")):
        raise ValueError("Protected list failed the distance check")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("lookup_runs"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    run(args.cache, args.runs, args.out, args.fetch)
