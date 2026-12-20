"""Plot measured coverage. Run after demo.py --case main --check."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pooled_geometry import read_plane
from public_data import label, prepare, CATALOG

PANELS = ("139", "814", "1667", "pherc1667-w028")
NAMES = ("PHerc. 139", "PHerc. 814", "PHerc. 1667", "PHerc. 1667")
DETAIL = ("w016", "46527", "w029", "w028 to w029")
PALETTE = ("#e3eaee", "#d0a474", "#385674", "#06a885")
INK, GRAY = "#162e40", "#40596b"


def font(size, bold=False):
    for path in (("DejaVuSans-Bold.ttf", "segoeuib.ttf", "Arial Bold.ttf") if bold else
                 ("DejaVuSans.ttf", "segoeui.ttf", "Arial.ttf")):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def counts(root, runs, key):
    """Read only masks and exported crop coordinates. Never choose by positive ink."""
    sup, _ = read_plane(label(root, key, "supervision_mask"))
    with (runs/(key+".csv")).open(encoding="utf-8", newline="") as fp:
        records = list(csv.DictReader(fp))
    details = json.loads((runs/(key+".json")).read_text(encoding="utf-8"))
    covered = []
    for name in ("original", "drop", "matched"):
        eligible = np.zeros_like(sup)
        for row in records:
            if row["role"] != name:
                continue
            y0, x0, y1, x1 = [int(row[k]) for k in ("y0", "x0", "y1", "x1")]
            eligible[y0:y1, x0:x1] = True
        eligible &= sup
        if int(eligible.sum()) != details[name]["labels"]:
            raise ValueError(f"{key} has mismatched inputs")
        covered.append(eligible)
    new = covered[2] & ~covered[1]
    y, x = np.nonzero(new)
    if not y.size:
        raise ValueError("This figure expects the primary lists")
    # Identical square before and after. Select a 256-pixel cell on a fixed
    # non-overlapping lattice, by the number of regained training positions.
    stride = (sup.shape[1]+255)//256
    index = np.bincount(y//256*stride + x//256).argmax()
    i, j = divmod(int(index), stride)
    top, left = min(i*256, sup.shape[0]-256), min(j*256, sup.shape[1]-256)
    idx = np.s_[top:top+256, left:left+256]
    out = []
    for n, support in enumerate(covered):
        val = sup[idx].astype("u1")
        val[support[idx]] = 2
        if n == 2:
            val[new[idx]] = 3
        out.append(val)
    return details, out, left, top, int(new[idx].sum())


def plot(root, runs, target):
    prepare(root, PANELS)
    colors = np.array([list(bytes.fromhex(c[1:])) for c in PALETTE], np.uint8)
    canvas = Image.new("RGB", (1488, 1510), "#fafbfd")
    d = ImageDraw.Draw(canvas)

    def label_at(x, y, text, size, bold=False, ink=INK):
        d.text((x, y), text, fill=ink, font=font(size, bold), anchor="lt")

    label_at(48, 34, "Keeping training labels within reach", 43, True)
    label_at(50, 100, "Four public surfaces  /  Same 256 × 256 window across each row  /  Nominal pitch 9.596 µm", 23, ink=GRAY)
    for n, (x, txt) in enumerate(zip((50, 372, 723, 1002), ("No supervision", "Unreached label", "Reached label", "Regained by exchange"))):
        d.rectangle((x, 151, x+23, 174), fill=PALETTE[n])
        label_at(x+35, 151, txt, 21, ink=GRAY)
    for x, txt in zip((50, 385, 692, 987, 1268), ("Training surface", "Original", "Drop only", "Exchange", "All gains")):
        label_at(x, 218, txt, 23, True)
    for n, key in enumerate(PANELS):
        info, planes, left, top, shown = counts(root, runs, key)
        y = 269+n*292
        d.line((48, y-15, 1438, y-15), fill="#ccd6de", width=1)
        label_at(50, y+36, NAMES[n], 30, True)
        label_at(50, y+86, DETAIL[n], 24, ink=GRAY)
        label_at(50, y+143, f"x {left}   y {top}", 19, ink=GRAY)
        label_at(50, y+183, f"Here  +{shown:,}", 21, True, ink="#007763")
        for x, plane in zip((307, 616, 925), planes):
            canvas.paste(Image.fromarray(colors[plane]), (x, y))
        label_at(1245, y+47, f"+{info['gain']:,}", 33, True, ink="#006f5b")
        label_at(1245, y+105, f"{info['gain_ink']:,} ink", 22)
        label_at(1245, y+154, f"{info['matched']['crops']:,} crops", 19, ink=GRAY)
        print(CATALOG[key]["case"], "x, y", left, top, "in frame", shown, "all", info["gain"])
    label_at(50, 1441, "Each view highlights the grid cell gaining the most labels. Totals at right cover each full surface.", 21, ink=GRAY)
    label_at(50, 1474, "Vesuvius Challenge / scrollprize ink_9um   •   Coverage is measured before training.", 18, ink=GRAY)
    target.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(target, optimize=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, default=Path("data"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("coverage.png"))
    args = ap.parse_args()
    plot(args.cache, args.runs, args.out)
