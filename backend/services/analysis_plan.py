"""Gene-panel identity helpers shared by score bookkeeping.

A gene panel is compared, hashed and overlapped by set identity rather than by
the literal order someone typed. These helpers are what makes a reordered panel
read as the same panel while any genuine membership change stays visible; the
statistical gates and the score registry both rely on that distinction.

Nothing here names an organism, tissue, disease or pathway, and nothing may be
added that does. ScAI is a general-purpose platform.
"""
from __future__ import annotations

import hashlib
from typing import Iterable, Optional, Sequence


def canonical_panel(genes: Optional[Iterable[str]]) -> list[str]:
    """Order- and duplicate-insensitive form of a gene panel.

    Two panels differing only in ordering are the same panel; hashing the sorted
    unique set means a reordering does not read as tampering, while a genuine
    membership change always does. Comparison is case-insensitive because symbol
    casing is an organism convention, not panel content.
    """
    if not genes:
        return []
    seen: dict[str, str] = {}
    for gene in genes:
        text = str(gene).strip()
        if not text:
            continue
        seen.setdefault(text.lower(), text)
    return [seen[k] for k in sorted(seen)]


def panel_hash(genes: Optional[Iterable[str]]) -> str:
    """Stable digest of a panel's membership."""
    canonical = canonical_panel(genes)
    if not canonical:
        return ""
    joined = "\n".join(g.lower() for g in canonical)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def panel_overlap(a: Sequence[str], b: Sequence[str]) -> dict:
    """How much two panels share, as containment rather than Jaccard.

    Containment -- the shared count over the SMALLER panel -- is the statistic
    that matters here. Jaccard punishes a size difference that is not the issue:
    a small panel wholly inside a large one is entirely redundant with it, yet
    scores low on Jaccard precisely because the large one has other members. The
    question being asked is whether one panel's result is already contained in
    the other's, and containment is that question.

    Symmetric, so callers need not order the arguments.
    """
    left = {g.lower(): g for g in canonical_panel(a)}
    right = {g.lower(): g for g in canonical_panel(b)}
    shared_keys = sorted(set(left) & set(right))
    union = len(set(left) | set(right))
    smaller = min(len(left), len(right))
    return {
        "shared": [left[k] for k in shared_keys],
        "n_shared": len(shared_keys),
        "n_a": len(left),
        "n_b": len(right),
        "jaccard": (len(shared_keys) / union) if union else 0.0,
        "containment": (len(shared_keys) / smaller) if smaller else 0.0,
    }
