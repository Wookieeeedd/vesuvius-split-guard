"""Small integration boundary. Never return validation crops inside the training list."""
from __future__ import annotations

from pathlib import Path

from split_guard import select


def repair_training(training, validation, train_mesh, val_mesh, *, context=False,
                    policy="matched", workers=2, radius=80.):
    """Repair one flat training segment against one explicit validation segment.

    Arguments are the actual training and validation patch lists. Use the same
    validation list when checking several training charts on the same scan.
    Never concatenate the validation copies when assembling the final dataset.
    """
    training, validation = list(training), list(validation)
    if not training or any(p.is_validation for p in training):
        raise ValueError("Provide only training crops in the first list")
    if not validation or any(not p.is_validation for p in validation):
        raise ValueError("Provide one nonempty held-out list in the second argument")
    ref = validation[0].segment
    if not ref.validation_mask or ref.scale != 0 or ref.data_config.mode != "flat":
        raise ValueError("Expected a flat held-out segment at scale zero")
    vp = Path(ref.validation_mask)
    for p in validation:
        z, i, j, zz, ii, jj = p.bbox
        if (p.segment is not ref or p.is_unlabeled or not p.supervision_mask or
                Path(p.supervision_mask).resolve() != vp.resolve() or
                z != 2 or zz != 19 or min(i, j) < 0 or ii-i != 128 or jj-j != 128):
            raise ValueError("Invalid or mixed held-out list")
    if policy not in ("matched", "drop", "add"):
        raise ValueError("Unknown repair policy")
    sp = training[0].segment.supervision_mask
    if not sp:
        raise ValueError("Expected labelled training crops")
    plans, report = select(training+validation, sp, train_mesh, vp, val_mesh,
                           context=validation if context else None, workers=workers, radius=radius)
    result = [p for p in plans[policy] if not p.is_validation]
    if not result:
        raise ValueError("No suitable training crops remain for this representation")
    return result, report
