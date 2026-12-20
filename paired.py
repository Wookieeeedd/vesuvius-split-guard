"""Preserve common training indices in comparisons that use the same sampler seed."""
from __future__ import annotations


def place_at_retired(drop, matched):
    """Align two equal-length orderings of a single training segment.

    This couples draws. It has no expected advantage under uniform shuffling.
    """
    drop, matched = list(drop), list(matched)
    if not drop or len(drop) != len(matched):
        raise ValueError("Require one pair of nonempty equal-length training lists")
    for p in drop+matched:
        if p.is_validation or p.is_unlabeled or p.segment is not drop[0].segment:
            raise ValueError("Expected one supervised training segment")
    old = {p.bbox for p in drop}
    new = {p.bbox: p for p in matched}
    if len(new) != len(matched) or len(old) != len(drop):
        raise ValueError("Duplicate training window")
    fill = iter(p for p in matched if p.bbox not in old)
    return [new[p.bbox] if p.bbox in new else next(fill) for p in drop]
