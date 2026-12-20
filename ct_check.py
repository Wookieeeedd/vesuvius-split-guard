"""Independent CT presence check for all newly covered pixels. No model or imputation."""
from __future__ import annotations

import json

import numpy as np

from public_data import CATALOG


def valid_supervision(volume, supervised, *, annotation=8, strict=False):
    """For unnormalized arrays. Apply before augmentation, after choosing the Z window.

    Use annotation=8-offset for a jittered flat window. Nonzero is only
    a data-presence check. The rendering and the annotation can still be wrong.
    """
    if (volume.ndim != 3 or volume.shape[0] != 17 or volume.dtype != np.uint8 or
            supervised.dtype != bool or volume.shape[1:] != supervised.shape):
        raise ValueError("Expected 17 raw uint8 planes and one binary mask")
    if annotation not in range(17):
        raise ValueError("Annotation is outside the chosen window")
    return supervised & (np.all(volume != 0, axis=0) if strict else volume[annotation] != 0)


def coverage(root, key, recovered, ink):
    """Evaluate the pinned nominal 17-plane central window and its raw support."""
    desc = CATALOG[key]
    if not recovered.any():
        return dict(total=0, center=0, center_ink=0, full=0, full_ink=0, empty_109=0)
    folder = root/"ct"/desc["case"]
    attrs = json.loads((folder/".zarray").read_text(encoding="utf-8"))
    if (attrs["shape"] != [109, *recovered.shape] or attrs["chunks"] != [109, 128, 128]
            or attrs["compressor"] is not None or attrs["dtype"] != "|u1" or attrs["order"] != "C"):
        raise ValueError("Unexpected level-2 surface volume")
    result = dict(total=0, center=0, center_ink=0, full=0, full_ink=0, empty_109=0)
    y, x = np.nonzero(recovered)
    for i, j in sorted(set(zip(y//128, x//128))):
        part = f"0/{i}/{j}"
        if part not in desc["volume"]:
            raise ValueError(f"{part} is outside the pinned CT check")
        idx = np.s_[i*128:i*128+128, j*128:j*128+128]
        gain, pos = recovered[idx], ink[idx]
        raw = np.fromfile(folder/part, np.uint8).reshape(109, 128, 128)
        n, m = gain.shape
        raw = raw[:, :n, :m]
        image = np.rint(raw[21:89].reshape(17, 4, n, m).mean(1)).astype("u1")
        center = valid_supervision(image, gain)
        full = valid_supervision(image, gain, strict=True)
        result["total"] += int(gain.sum())
        result["center"] += int(center.sum())
        result["center_ink"] += int((center & pos).sum())
        result["full"] += int(full.sum())
        result["full_ink"] += int((full & pos).sum())
        result["empty_109"] += int((gain & ~raw.any(0)).sum())
    return result
