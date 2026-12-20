"""Small independent CT probe. Run the main demo before this optional comparison."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from pooled_geometry import read_plane
from public_data import CATALOG, MAIN, S3, fetch, label, prepare

ROLES = ("drop", "matched")
NAMES = ("drop_count", "matched_count", "drop_equal", "matched_equal")
JSON = Path(__file__).with_name("probe.json")
EXPECTED = Path(__file__).with_name("expected.json")
CHECKS = json.loads(EXPECTED.read_text("utf-8"))
INPUT = json.loads(JSON.read_text("utf-8"))
WIDTH = 68


def read_lists(folder, key):
    groups = {r: [] for r in ("original", "validation", *ROLES)}
    with (folder/(key+".csv")).open(newline="", encoding="utf-8") as file:
        for p in csv.DictReader(file):
            if p["case"] != CATALOG[key]["case"]:
                raise ValueError(f"Wrong segment for {key}")
            if p["role"] in groups:
                groups[p["role"]].append(tuple(int(p[v]) for v in ("z0", "y0", "x0", "z1", "y1", "x1")))
    for role, boxes in groups.items():
        ref = CHECKS[key]
        required = ref["val_boxes"] if role == "validation" else ref[role]["boxes"]
        if hashlib.sha256(np.asarray(boxes, "<i4").tobytes()).hexdigest() != required:
            raise ValueError(f"Run the unmodified main demo. Wrong list for {key} {role}")
    return groups


def check_data(cache, key, download):
    desc = CATALOG[key]
    folder = cache/"ct"/desc["case"]
    jobs = []
    for part, sha in INPUT[key]["chunks"].items():
        url = S3+desc["surface"]+part
        dest = folder/part
        if not dest.resolve().is_relative_to(cache.resolve()):
            raise ValueError("Invalid path")
        if not download and not dest.exists():
            raise FileNotFoundError("Run with --fetch")
        jobs.append((url, dest, sha))
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, jobs))
    path = folder/".zarray"
    if json.loads(path.read_text(encoding="utf-8"))["fill_value"] != 0:
        raise ValueError("Volume must have zero fill")
    for part in INPUT[key]["sparse_zero"]:
        if (folder/part).exists():
            raise ValueError(f"Unexpected data at {key}/{part}")


def load_blocks(cache, key):
    folder = cache/"ct"/CATALOG[key]["case"]
    chunks = {}
    for part in INPUT[key]["chunks"]:
        raw = np.fromfile(folder/part, np.uint8).reshape(109, 128, 128)
        index = tuple(map(int, part.split("/")[1:]))
        ct = np.rint(raw[13:97].reshape(21, 4, 128, 128).mean(1, dtype="f")).astype("u1")
        chunks[index] = (ct, raw.any(axis=0))
    missing = (np.zeros((21, 128, 128), "u1"), np.zeros((128, 128), bool))
    for part in INPUT[key]["sparse_zero"]:
        chunks[tuple(map(int, part.split("/")[1:]))] = missing
    return chunks


def patch(chunks, shape, box):
    z, y, x, zz, yy, xx = box
    yy, xx = min(shape[0], yy), min(shape[1], xx)
    img = np.zeros((17, 128, 128), "u1")
    found = np.zeros((128, 128), bool)
    for i in range(y//128, (yy-1)//128+1):
        for j in range(x//128, (xx-1)//128+1):
            a, b = 128*i, 128*j
            t, l = max(a, y), max(b, x)
            h, w = min(yy, a+128), min(xx, b+128)
            r = np.s_[t-y:h-y, l-x:w-x]
            s = np.s_[t-a:h-a, l-b:w-b]
            raw, any_plane = chunks[i, j]
            img[:, *r] = raw[z:zz, *s]
            found[r] = any_plane[s]
    return img, found


def features(image, i, j):
    """17 intensities and 51 contrasts. No pixels outside this crop."""
    integral = np.pad(np.concatenate((image, image != 0), axis=0),
                      ((0, 0), (1, 0), (1, 0))).cumsum(1, dtype=np.int32)
    np.cumsum(integral, 2, out=integral)
    integral = integral.transpose(1, 2, 0).copy()
    center = image[:, i, j].T.astype("d")
    values = [center]
    for r in (1, 4, 12):
        t, b = np.maximum(0, i-r), np.minimum(128, i+r+1)
        l, h = np.maximum(0, j-r), np.minimum(128, j+r+1)
        total = integral[b, h]-integral[t, h]-integral[b, l]+integral[t, l]
        mean = total[:, :17]/np.maximum(1, total[:, 17:])
        values.append(np.where(center != 0, center-mean, 0))
    return np.concatenate(values, axis=1)


def moment(x, y, weights=None):
    data = np.column_stack((x, y, np.ones(len(y))))
    if weights is not None:
        data *= np.sqrt(weights[:, None])
    return data.T @ data


def fit(moment_sum):
    """Raw-input coefficients equivalent to ridge on standardised training values."""
    cov = moment_sum[:-1, :-1]/moment_sum[-1, -1]
    avg = moment_sum[:-1, -1]/moment_sum[-1, -1]
    cov -= np.outer(avg, avg)
    sd2 = np.maximum(1e-8, np.diag(cov)[:-1])
    coef = np.linalg.solve(cov[:-1, :-1]+np.diag(.01*sd2), cov[:-1, -1])
    return np.r_[coef, avg[-1]-avg[:-1]@coef]


def score(y, pred):
    n, pos = int(len(y)), int(y.sum())
    selected = pred >= .5
    tp, fp = int(np.sum(y & selected)), int(np.sum(~y & selected))
    result = dict(valid=n, positives=pos, prevalence=pos/n if n else None,
                  tp50=tp, fp50=fp, recall50=tp/pos if pos else None,
                  fpr50=fp/(n-pos) if n>pos else None, ap=None, auc=None, fpr80=None)
    if pos == 0 or n == pos:
        return result
    order = np.argsort(-pred, kind="stable")
    last = np.r_[np.diff(pred[order]) != 0, True]
    hit = np.r_[0, np.cumsum(y[order])[last]]
    count = np.r_[0, np.flatnonzero(last)+1]
    fpr = (count-hit)/(n-pos)
    recall = hit/pos
    j = np.searchsorted(recall, .8)
    frac = (.8-recall[j-1])/(recall[j]-recall[j-1])
    result.update(ap=float(np.diff(recall)@(hit[1:]/count[1:])),
                  auc=float(np.trapezoid(recall, fpr)),
                  fpr80=float(fpr[j-1]+frac*(fpr[j]-fpr[j-1])))
    return result


def accumulate(cache, runs, output, key):
    """Build sufficient statistics and common test views. No cross-chart matching."""
    started = time.monotonic()
    lists = read_lists(runs, key)
    need = sorted(set(lists["original"] + lists["matched"] + lists["validation"]))
    by_role = {role: set(v) for role, v in lists.items()}
    desc = CATALOG[key]
    sup, _ = read_plane(label(cache, key, "supervision_mask"))
    val = np.zeros_like(sup)
    if desc["protect"] == key:
        val, _ = read_plane(label(cache, key, "validation_mask"))
    if (sup & val).any():
        raise ValueError("Non-disjoint training and validation masks")
    ink, _ = read_plane(label(cache, key, "inklabels"))
    flat = np.flatnonzero(sup | val)
    shape = sup.shape
    index = np.full(shape, -1, "i")
    index.flat[flat] = np.arange(len(flat), dtype="i")
    sup, val, ink = [m.flat[flat] for m in (sup, val, ink)]
    chunks = load_blocks(cache, key)
    freq = np.zeros((4, len(flat)), "i")
    policies = ("original", "drop", "matched", "validation")
    for box in need:
        _, y, x, _, yy, xx = box
        t = index[y:yy, x:xx]
        idx = t[t >= 0]
        for j, role in enumerate(policies):
            if box in by_role[role]:
                freq[j, idx[(sup if j < 3 else val)[idx]]] += 1
    original, drop, matched, valid = freq > 0
    ref = CHECKS[key]
    if np.any(drop & ~matched) or np.any(drop & ~original):
        raise ValueError("Lost coverage")
    for r, count in zip(policies[:3], freq):
        if (int(count.sum()), int((count > 0).sum()), int((ink & (count>0)).sum())) != tuple(
                ref[r][k] for k in ("occurrences", "labels", "ink")):
            raise ValueError(f"{r} counts disagree with reference")
    groups = dict(common=drop, gained=matched & ~drop, excluded=original & ~matched,
                  validation=valid)
    if np.any(val != valid):
        raise ValueError(f"Uncovered validation points: {int((val & ~valid).sum())}")

    total = np.zeros((len(flat), WIDTH), "d")
    n = np.zeros(len(flat), "i")
    centre, full, present = np.zeros((3, len(flat)), bool)
    sums = np.zeros((4, WIDTH+2, WIDTH+2))
    for box in need:
        _, y, x, _, yy, xx = box
        t = index[y:yy, x:xx]
        i, j = np.nonzero(t >= 0)
        idx = t[i, j]
        use = (sup[idx] & (box in by_role["original"] or box in by_role["matched"]))
        use |= val[idx] & (box in by_role["validation"])
        i, j, idx = i[use], j[use], idx[use]
        if len(idx) == 0:
            continue
        img, any_plane = patch(chunks, shape, box)
        here = img[8, i, j] != 0
        all17 = np.all(img[:, i, j] != 0, axis=0)
        for state, current in ((centre, here), (full, all17), (present, any_plane[i, j])):
            if np.any((n[idx] > 0) & (state[idx] != current)):
                raise ValueError("Inconsistent overlapping CT samples")
            state[idx] = current
        n[idx] += 1
        idx = idx[here]
        feats = features(img, i[here], j[here])
        total[idx] += feats
        which = sup[idx]
        ids = idx[which]
        if not len(ids):
            continue
        obs = feats[which]
        y_obs = ink[ids]
        raw = None
        for v, role in enumerate(ROLES):
            if box in by_role[role]:
                if raw is None:
                    raw = moment(obs, y_obs)
                sums[v] += raw
                sums[v+2] += moment(obs, y_obs, 1/freq[1+v, ids])
    if not np.array_equal(n > 0, original | matched | valid):
        raise ValueError("Unexpected views")
    for j in (0, 1):
        observations = freq[j+1, centre]
        expected = [observations.sum(), (observations > 0).sum()]
        if not np.allclose(sums[[j,j+2], -1, -1], expected, atol=1e-4, rtol=0):
            raise ValueError("Probe fit count disagreement")
    stats = []
    for name, mask in dict(**groups, original=original, matched=matched).items():
        stats.append(dict(case=key, group=name, total=int(mask.sum()), ink=int((mask&ink).sum()),
                          center=int((mask&centre).sum()), center_ink=int((mask&centre&ink).sum()),
                          full=int((mask&full).sum()), full_ink=int((mask&full&ink).sum()),
                          empty_109=int((mask&~present).sum())))
        if name == "gained" and any(stats[-1][k]!=v for k, v in ref["ct"].items()):
            raise ValueError("CT support mismatch")
    np.divide(total, np.maximum(1, n)[:, None], out=total)
    base = output/key
    np.save(base.with_suffix(".npy"), total, allow_pickle=False)
    np.savez(base.with_suffix(".npz"), moments=sums, label=ink, flat=flat, centre=centre,
             **groups)
    return dict(code=fingerprint(), stats=stats, seconds=time.monotonic()-started,
                sha=[digest(base.with_suffix(t)) for t in (".npy", ".npz")])


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint():
    return [digest(f) for f in (Path(__file__), JSON, EXPECTED)]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        w = csv.DictWriter(file, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def evaluate(output):
    summaries, moments = [], {}
    for key in MAIN:
        record = json.loads((output/(key+".json")).read_text("utf-8"))
        if record["code"] != fingerprint() or record["sha"] != [
                digest((output/key).with_suffix(t)) for t in (".npy", ".npz")]:
            raise ValueError(f"Stale files for {key}. Select a fresh output directory.")
        summaries += record["stats"]
        with np.load(output/(key+".npz")) as f:
            moments[key] = f["moments"]
    write_csv(output/"coverage.csv", summaries)
    results, coeff = [], {}
    for key in MAIN:
        scroll = CATALOG[key]["protect"]
        train = [k for k in MAIN if CATALOG[k]["protect"] != scroll]
        sums = sum(moments[k] for k in train)
        coef = np.stack([fit(d) for d in sums], axis=1)
        coeff[scroll] = dict(train=train, order=NAMES, weight=sums[:, -1, -1].tolist(),
                             values=coef.tolist())
        mu = np.load(output/(key+".npy"), mmap_mode="r")
        with np.load(output/(key+".npz")) as f:
            predictions = mu @ coef[:-1] + coef[-1]
            for group in ("validation", "common", "gained", "excluded"):
                mask = f[group] & f["centre"]
                if not f[group].any():
                    continue
                truth = f["label"][mask]
                for col, method in enumerate(NAMES):
                    result = score(truth, predictions[mask, col])
                    results.append(dict(scroll=scroll, test=key, group=group, method=method, **result))
                    if group == "validation":
                        print(key, method, result["valid"], result["ap"], result["fpr80"])
    write_csv(output/"scores.csv", results)
    (output/"ridge.json").write_text(json.dumps(coeff, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("probe_runs"))
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.cache, MAIN, ct=True, download=args.fetch)
    for k in MAIN:
        check_data(args.cache, k, args.fetch)
        read_lists(args.runs, k)
        path = args.out/(k+".json")
        if not path.exists():
            record = accumulate(args.cache, args.runs, args.out, k)
            path.write_text(json.dumps(record, indent=2)+"\n", encoding="utf-8")
            print(k, round(record["seconds"], 2), "s")
    evaluate(args.out)


if __name__ == "__main__":
    main()
