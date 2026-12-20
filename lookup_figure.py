"""Plot measured validation stress-test outcomes from the lookup CSV."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw

from figure import INK, GRAY, font

METHODS = (("direct", "original"), ("reversed", "original"),
           ("direct", "drop"), ("direct", "matched"))
LABELS = ("Original", "Reversed depth", "Drop only", "Exchange")
NAVY, OCHRE, GREEN = "#355974", "#aa5a28", "#007f69"


def plot(path, out):
    with path.open(encoding="utf-8", newline="") as stream:
        values = {(r["order"], r["role"], r["group"]): r for r in csv.DictReader(stream)}
    if len(values) != 24:
        raise ValueError("Expected the complete stress-test report")
    canvas = Image.new("RGB", (1488, 896), "#fafbfd")
    d = ImageDraw.Draw(canvas)

    def label(x, y, text, size, bold=False, ink=INK, anchor="lt"):
        d.text((x, y), text, fill=ink, font=font(size, bold), anchor=anchor)

    total = int(values["direct", "original", "all"]["n"])
    near = int(values["direct", "original", "near"]["n"])
    label(51, 42, "Can CT alone locate a training patch?", 42, True)
    label(52, 109, f"PHerc. 1667    /    w028 training    /    w029 validation    /    {total:,} fixed queries", 25, ink=GRAY)
    label(52, 191, "A     Matches within four voxels", 27, True)
    label(52, 240, "Count across all queries", 21, ink=GRAY)
    label(805, 191, "B     Agreement with ink labels", 27, True)
    label(805, 240, f"Dice for {near:,} queries near training data", 21, ink=GRAY)
    d.line((758, 186, 758, 677), fill="#ccd6de", width=2)
    # Reserve both label and number gutters for wider font metrics on Linux.
    left, right = 292, 1045
    size = 306
    label_size, number_size = 22, 20
    while max(d.textbbox((0, 0), s, font=font(label_size, True), anchor="lt")[2]
              for s in LABELS) > 216 and label_size > 10:
        label_size -= 1
    while max(-d.textbbox((0, 0), s, font=font(number_size, True), anchor="rt")[0]
              for s in ("1,500", "0.999", "1.000")) > 68 and number_size > 10:
        number_size -= 1
    for i, ((order, role), name) in enumerate(zip(METHODS, LABELS)):
        y = 319+i*96
        color = OCHRE if i == 0 else NAVY if i == 1 else GREEN
        a, b = values[order, role, "all"], values[order, role, "near"]
        count = int(a["within4"])
        val = float(b["dice"])
        if count > 1500 or not 0 <= val <= 1:
            raise ValueError("Range mismatch")
        for x, text, width in ((left, f"{count:,}", count/1500), (right, f"{val:.3f}", val)):
            d.rectangle((x, y, x+size, y+28), fill="#e1e9ee")
            if width:
                d.rectangle((x, y, x+round(width*size), y+28), fill=color)
            label(x+size+86, y+1, text, number_size, True, color, "rt")
        label(52, y+1, name, label_size, True)
        label(805, y+1, name, label_size, True)
        marker = right+round(size*float(b["shuffle_max"]))
        d.line((marker, y-6, marker, y+34), fill="#122d42", width=4)
    for x, cap in ((left, "1,500"), (right, "1.0")):
        label(x, 656, "0", 18, ink=GRAY)
        label(x+size, 656, cap, 18, ink=GRAY, anchor="rt")
    d.line((52, 722, 1435, 722), fill="#ccd6de", width=2)
    label(52, 756, "The dark mark shows the largest Dice in 99 local shuffles for each row in panel B.", 23, True)
    label(52, 804, "CT similarity chooses the patch. Geometry filters the training list and checks the match.", 22, ink=GRAY)
    label(52, 850, "Vesuvius Challenge  /  scrollprize ink_9um    •    One known overlap, no estimate for a neural network", 19, ink=GRAY)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out, optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("lookup_runs/audit.csv"))
    parser.add_argument("--out", type=Path, default=Path("lookup.png"))
    args = parser.parse_args()
    plot(args.input, args.out)
