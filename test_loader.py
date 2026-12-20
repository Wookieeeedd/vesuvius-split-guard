from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import tifffile
import zarr

from ct_check import valid_supervision
from demo import discover
from paired import place_at_retired
from pooled_geometry import identifiers, read_plane
from split_guard import select
from villa_bridge import repair_training


class PublicFormatTests(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        root = Path(cache.name)
        self.mesh = root/"123-on-456-2.399um.tifxyz"
        self.mesh.mkdir()
        (self.mesh/"meta.json").write_text(json.dumps(dict(format="tifxyz", scale=[.05]*2)))
        y, x = np.indices((64, 64))
        for name, a in zip("xyz", (20*x+10, 20*y+10, x*0+25)):
            tifffile.imwrite(self.mesh/(name+".tif"), a.astype("f"), metadata=None)
        self.st = dict(case="toy", annotation_center_channel=10,
                       format="aligned-public-level2-zmean4-21slice-v1", source_z_slice=[13, 97],
                       z_pool="21 complete means of 4 source planes", source_shape_zyx=[109, 320, 320],
                       source_surface_volume_level=2, output_resolution_um_zyx=[9.596]*3,
                       source_resolution_um_zyx=[2.399, 9.596, 9.596],
                       source_surface_volume="https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
                                             "Example/segments/123-a/surface-volumes/2.399um-a-volume-456.zarr")
        self.sp = root/"toy_supervision_mask.zarr"
        self.vp = root/"toy_validation_mask.zarr"
        sup, val = np.zeros((2, 320, 320), bool)
        sup[12:80, 5:61] = True
        sup[110:120, 110:130] = True
        val[160:200, 160:200] = True
        for path, raw in [(self.sp, sup), (self.vp, val)]:
            group = zarr.open_group(path, mode="w", zarr_format=2)
            group.attrs.update(self.st)
            array = group.create_array("0", shape=(21, 320, 320), chunks=(21, 128, 128), dtype="u1")
            array[10] = raw.astype("u1")
        self.t, self.v = discover("toy", self.sp, self.vp, sup, val)

    def test_patch_roles(self):
        plans, result = select(self.t+self.v, self.sp, self.mesh, self.vp, self.mesh)
        train, _ = repair_training(self.t, self.v, self.mesh, self.mesh)
        self.assertTrue(train)
        self.assertGreater(result["rejected"], 0)
        self.assertEqual(train, [p for p in plans["matched"] if not p.is_validation])
        self.assertEqual(len(train), sum(not p.is_validation for p in plans["drop"]))
        self.assertEqual([id(p) for p in plans["matched"] if p.is_validation],
                         [id(p) for p in self.v])
        self.assertTrue(all(not p.is_validation and p.segment is self.t[0].segment for p in train))

    def test_whole_scroll_holdout_is_never_repaired(self):
        val = SimpleNamespace(split="validation")
        seg = self.t[0].segment
        seg.data_config.datasets = [SimpleNamespace(split="train"), val]
        with self.assertRaisesRegex(ValueError, "whole-scroll"):
            repair_training(self.t, self.v, self.mesh, self.mesh)
        seg.data_config.datasets = []
        seg.source = val
        with self.assertRaisesRegex(ValueError, "whole-scroll"):
            select(self.t, self.sp, self.mesh, self.vp, self.mesh)
        seg.source = None
        bad = SimpleNamespace(segment=SimpleNamespace(data_config=seg.data_config, source=val))
        with self.assertRaisesRegex(ValueError, "whole-scroll"):
            select(self.t, self.sp, self.mesh, self.vp, self.mesh, context=[bad])

    def test_role_reversals(self):
        for training, held in [(self.t+self.v, self.v), (self.t, []), (self.v, self.t)]:
            with self.assertRaises(ValueError):
                repair_training(training, held, self.mesh, self.mesh)

    def test_unlabeled_or_duplicate(self):
        for item in (self.t[0], replace(self.t[0], is_unlabeled=True)):
            with self.assertRaises(ValueError):
                repair_training(self.t+[item], self.v, self.mesh, self.mesh)

    def test_wrong_scan_or_source(self):
        a = zarr.open_group(self.vp, mode="a")
        a.attrs["source_surface_volume"] = self.st["source_surface_volume"].replace("456", "457")
        with self.assertRaisesRegex(ValueError, "Different scan"):
            repair_training(self.t, self.v, self.mesh, self.mesh)
        with self.assertRaises(ValueError):
            identifiers(dict(source_surface_volume="https://example.com/1.zarr"))

    def test_preserve_training_indices(self):
        old = self.t[:5]
        paired = place_at_retired(old, self.t[2:7])
        self.assertEqual(paired[:2], self.t[5:7])
        self.assertEqual(paired[2:], self.t[2:5])
        with self.assertRaises(ValueError):
            place_at_retired(old, old[:-1])
        with self.assertRaises(ValueError):
            place_at_retired(old, old[:-1]+self.v[:1])

    def test_bad_mask(self):
        a = zarr.open_array(self.sp/"0", mode="a")
        a[11, 0, 0] = 1
        with self.assertRaises(ValueError):
            read_plane(self.sp)
        a[11, 0, 0] = 0
        a[10, 0, 0] = 255
        with self.assertRaises(ValueError):
            read_plane(self.sp)

    def test_incomplete_context(self):
        with self.assertRaisesRegex(ValueError, "misses"):
            select(self.t, self.sp, self.mesh, self.vp, self.mesh, context=[])

    def test_centre_offset_and_zero_fill(self):
        v = np.ones((17, 12, 12), "u1")
        s = np.ones((12, 12), bool)
        v[:, 0, 0] = 0
        v[8, 0, 1] = 0
        v[1, 0, 2] = 0
        self.assertEqual(valid_supervision(v, s).sum(), 142)
        self.assertEqual(valid_supervision(v, s, annotation=6).sum(), 143)
        self.assertEqual(valid_supervision(v, s, strict=True).sum(), 141)
        with self.assertRaises(ValueError):
            valid_supervision(v.astype(float), s)


if __name__ == "__main__":
    unittest.main()
