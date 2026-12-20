"""Offline checks for the two complete lists supplied with this release."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest

from main_lists import HERE, TRAIN, VALID, read_main, rebuild, _check_segments
from public_data import CATALOG, MAIN


class MainListTests(unittest.TestCase):
    def test_exact_main_split(self):
        training, validation = read_main()
        self.assertEqual(len(training), 2843)
        self.assertEqual(len(validation), 1050)
        self.assertEqual(sum(r[2] == "retained" for r in training), 2478)
        self.assertEqual(sum(r[2] == "replacement" for r in training), 365)
        self.assertTrue(all(r[2] == "original" for r in validation))
        ids = {(name, box) for name, box, _ in training + validation}
        self.assertEqual(len(ids), 3893)
        expected = json.loads((HERE/"expected.json").read_text(encoding="utf-8"))
        for k in MAIN:
            ref = expected[k]
            selected = [r for r in training if r[0] == CATALOG[k]["case"]]
            self.assertEqual(sum(r[2] == "replacement" for r in selected), ref["matched"]["new"])
            for source, count, sha in [(training, ref["matched"]["crops"], ref["matched"]["boxes"]),
                                       (validation, ref["validation"], ref["val_boxes"])]:
                boxes = [b for name, b, _ in source if name == CATALOG[k]["case"]]
                self.assertEqual(len(boxes), count)
                raw = b"".join(struct.pack("<6i", *b) for b in boxes)
                self.assertEqual(hashlib.sha256(raw).hexdigest(), sha)

    def test_mixed_stale_or_partial_export(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for name in (TRAIN, VALID):
                shutil.copyfile(HERE/name, folder/name)
            self.assertEqual(read_main(folder), read_main())
            for name in (TRAIN, VALID):
                src = (HERE/name).read_bytes()
                rows = src.splitlines(keepends=True)
                for bad in [b"".join(rows[:-1]), src+rows[1], b"".join([rows[0], rows[2], rows[1], *rows[3:]]),
                            (HERE/(VALID if name == TRAIN else TRAIN)).read_bytes()]:
                    (folder/name).write_bytes(bad)
                    with self.assertRaises(ValueError):
                        read_main(folder)
                (folder/name).write_bytes(src)
            (folder/TRAIN).write_bytes((HERE/TRAIN).read_bytes().replace(
                b"replacement", b"retained", 1))
            with self.assertRaises(ValueError):
                read_main(folder)

    def test_failed_rebuild_does_not_export(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for k in MAIN:
                (folder/(k+".csv")).write_text("case,role,z0,y0,x0,z1,y1,x1\n", encoding="ascii")
            with self.assertRaises(ValueError):
                rebuild(folder)
            self.assertFalse((folder/TRAIN).exists())
            self.assertFalse((folder/VALID).exists())

    def test_require_the_four_original_segments(self):
        def segment(k):
            return SimpleNamespace(segment_name=CATALOG[k]["case"], source=SimpleNamespace(split="train"),
                                   data_config=SimpleNamespace(mode="flat"), scale=0, image_volume="original",
                                   patch_size=(17, 128, 128), validation_mask=k == CATALOG[k]["protect"])

        with self.assertRaises(ValueError):
            _check_segments([segment(k) for k in MAIN[:3]])
        with self.assertRaises(ValueError):
            _check_segments([segment(MAIN[0]), segment(MAIN[0])])
        for attribute, value in [("segment_name", "unknown"), ("scale", 1), ("image_volume", None),
                                 ("source", SimpleNamespace(split="heldout")), ("validation_mask", None)]:
            group = [segment(k) for k in MAIN]
            setattr(group[0], attribute, value)
            with self.assertRaises(ValueError):
                _check_segments(group)


if __name__ == "__main__":
    unittest.main()
