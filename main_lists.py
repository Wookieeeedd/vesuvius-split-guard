"""Use the complete four-surface split directly. The CSV check needs only Python."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TRAIN = "main.training.csv"
VALID = "main.validation.csv"
DIGESTS = {
    TRAIN: "a9b64508ee6e8e5d8956958ac041a0d94d68f7926557388ae6ede7d7724ba263",
    VALID: "21c3382cac93be15a9abecc0eaca843f899ca490edab0f34a7878dc2bafee405",
}
HEADER = ["case", "role", "z0", "y0", "x0", "z1", "y1", "x1", "origin"]


def _check(filename, data):
    if hashlib.sha256(data).hexdigest() != DIGESTS[filename]:
        raise ValueError(f"{filename} differs from the verified split. Check inputs and order.")


def read_main(directory=HERE):
    """Return separate lists of (case, half-open ZYX bounds, origin), in sampler order."""
    result = []
    seen = set()
    for filename, role in [(TRAIN, "matched"), (VALID, "validation")]:
        data = (Path(directory)/filename).read_bytes()
        _check(filename, data)
        reader = csv.reader(io.StringIO(data.decode("ascii")))
        if next(reader) != HEADER:
            raise ValueError("Invalid split header")
        rows = []
        for row in reader:
            name, box = row[0], tuple(map(int, row[2:8]))
            if row[1] != role or (name, box) in seen:
                raise ValueError("Duplicate window or wrong role")
            seen.add((name, box))
            rows.append((name, box, row[-1]))
        result.append(rows)
    return tuple(result)


def _check_segments(segments):
    from pooled_geometry import identifiers, read_plane

    masks = json.loads((HERE/"main_masks.json").read_text(encoding="utf-8"))
    by_name = {}
    for segment in segments:
        name = segment.segment_name
        if name not in masks or name in by_name:
            raise ValueError("Use exactly one of each of the four original segments")
        by_name[name] = segment
        config = segment.data_config
        sources = (segment.source, *getattr(config, "datasets", ()))
        if any(getattr(d, "split", "train") != "train" for d in sources):
            raise ValueError("Preserve whole-scroll holdouts")
        if (segment.scale != 0 or tuple(segment.patch_size) != (17, 128, 128) or
                config.mode != "flat" or not segment.image_volume or
                bool(segment.validation_mask) != ("validation_mask" in masks[name])):
            raise ValueError(f"Unexpected data configuration for {name}")
    if set(by_name) != set(masks):
        raise ValueError("Missing surface in main split")
    for name, segment in by_name.items():
        for kind, expected in masks[name].items():
            path = getattr(segment, kind)
            if not path:
                raise ValueError(f"Missing {kind} for {name}")
            plane, attrs = read_plane(path)
            if (attrs["case"] != name or list(identifiers(attrs)) != expected["identifiers"] or
                    list(plane.shape) != expected["shape"] or
                    hashlib.sha256(memoryview(plane)).hexdigest() != expected["sha"]):
                raise ValueError(f"Different {kind} for {name}. Recompute the split.")
            del plane
    return by_name


def load_main(segments, directory=HERE):
    """Bind the two files to the four original Villa Segments with complete volumes."""
    from vesuvius.ink_detection.types import Patch

    train, valid = read_main(directory)
    source = _check_segments(segments)
    repaired = [Patch(segment=source[k], bbox=b) for k, b, _ in train]
    held = [Patch(segment=source[k], bbox=b, is_validation=True,
                  supervision_mask_override=source[k].validation_mask) for k, b, _ in valid]
    return repaired, held


def rebuild(runs):
    """Derive both files afresh from a default main or all demo. Fail on any discrepancy."""
    from public_data import MAIN

    runs = Path(runs)
    buffers = {name: io.StringIO(newline="") for name in DIGESTS}
    writers = {name: csv.writer(buf, lineterminator="\n") for name, buf in buffers.items()}
    for writer in writers.values():
        writer.writerow(HEADER)
    for key in MAIN:
        with (runs/(key+".csv")).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream)
            if next(reader) != HEADER[:-1]:
                raise ValueError("Unexpected audit header")
            rows = list(reader)
        filtered = {(row[0], *row[2:]) for row in rows if row[1] == "drop"}
        for row in rows:
            if row[1] == "matched":
                origin = "retained" if (row[0], *row[2:]) in filtered else "replacement"
                writers[TRAIN].writerow([*row, origin])
            elif row[1] == "validation":
                writers[VALID].writerow([*row, "original"])
    pending = {k: v.getvalue().encode("ascii") for k, v in buffers.items()}
    for name, data in pending.items():
        _check(name, data)
        target = runs/name
        if target.is_symlink() or (target.exists() and target.read_bytes() != data):
            raise ValueError(f"Use a fresh output directory to avoid replacing {target}")
    for name, data in pending.items():
        if not (runs/name).exists():
            with (runs/name).open("xb") as fp:
                fp.write(data)
    return read_main(runs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Rebuild from the demo's four primary audits")
    args = parser.parse_args()
    train, valid = rebuild(args.runs) if args.runs else read_main()
    n = sum(origin == "replacement" for _, _, origin in train)
    print(f"{TRAIN}  {len(train):,} training = {len(train)-n:,} retained + {n:,} replacements")
    print(f"{VALID}  {len(valid):,} validation, separate and unchanged")


if __name__ == "__main__":
    main()
