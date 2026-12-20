# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Per-point SAM view evidence for the indoor cleanup steps (read from the score arrays of the context).

Step 6 (``samcloud/engine/classify.py``, ``save_score_summary``) writes, next to ``top1/top2``, one value per point:
``seen_valid`` (views that saw the point and were not hidden by the depth check) and ``win1..3_class`` /
``win1..3_views`` (the three classes that won the point in the most views, 1-based class ids = label ids, 0 = none,
and the number of views each one won). The chain gets them through ``Context.scores`` like ``top2_class``.

Older runs have no such columns, and rows added after the vote (depth fill, plane fill) carry ``seen_valid = 0``.
A row without own evidence borrows the nearest evidenced row within ``reach_m`` ("neighbour evidence"); a row with
neither has no evidence (``has`` False, all shares 0), so the steps fall back to their geometry-only rule for it.
:func:`view_evidence` returns None when the columns are missing or carry no evidence at all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from samcloud.engine.indoor_cleanup.common import Context

EVIDENCE_KEYS = ("seen_valid", "win1_class", "win1_views", "win2_class", "win2_views", "win3_class", "win3_views")
_NOT_LOOKED_UP = -2


@dataclass
class EvidenceRows:
    """Evidence of a set of points (rows of the query index)."""

    has: np.ndarray    # bool: own or neighbour evidence
    valid: np.ndarray  # int: valid views of the evidence row (0 without evidence)
    cls: np.ndarray    # (n, 3) int: winner classes by rank (0 = none)
    share: np.ndarray  # (n, 3) float: views won by that class / valid views

    def class_share(self, class_id: int) -> np.ndarray:
        """Share of the valid views won by ``class_id`` (0 without evidence)."""
        out = np.where(self.cls == int(class_id), self.share, 0.0).sum(axis=1)
        return np.minimum(out, 1.0).astype(np.float32)

    def top(self) -> tuple[np.ndarray, np.ndarray]:
        """(class, share) of the view winner (rank 1)."""
        return self.cls[:, 0], self.share[:, 0]


class ViewEvidence:
    """Lazy per-point evidence lookup; neighbour borrowing is computed only for the rows a step asks for."""

    def __init__(self, ctx: Context, reach_m: float):
        scores = ctx.scores
        self.n_classes = len(ctx.class_names)
        self.seen_valid = np.asarray(scores["seen_valid"]).astype(np.int32)
        self.win_class = [np.asarray(scores[f"win{k}_class"]) for k in (1, 2, 3)]
        self.win_views = [np.asarray(scores[f"win{k}_views"]) for k in (1, 2, 3)]
        self.xyz = ctx.xyz
        self.reach = max(float(reach_m), 0.0)
        self.own = self.seen_valid > 0
        self._source = np.full(ctx.N, _NOT_LOOKED_UP, dtype=np.int64)
        self._tree = None
        self._evidenced = None

    @property
    def own_share(self) -> float:
        return float(self.own.mean()) if len(self.own) else 0.0

    def _sources(self, idx: np.ndarray) -> np.ndarray:
        """Evidence row of every point in ``idx`` (itself, the nearest evidenced row within reach, or -1)."""
        idx = np.asarray(idx, dtype=np.int64)
        pending = idx[self._source[idx] == _NOT_LOOKED_UP]
        if len(pending):
            pending = np.unique(pending)
            own = self.own[pending]
            self._source[pending[own]] = pending[own]
            rest = pending[~own]
            self._source[rest] = -1
            if len(rest) and self.reach > 0:
                from scipy.spatial import cKDTree

                if self._tree is None:
                    self._evidenced = np.flatnonzero(self.own)
                    self._tree = cKDTree(self.xyz[self._evidenced])
                distance, nearest = self._tree.query(self.xyz[rest], k=1, distance_upper_bound=self.reach, workers=-1)
                found = np.isfinite(distance)
                self._source[rest[found]] = self._evidenced[nearest[found]]
        return self._source[idx]

    def rows(self, idx: np.ndarray) -> EvidenceRows:
        source = self._sources(idx)
        has = source >= 0
        row = np.where(has, source, 0)
        valid = np.where(has, self.seen_valid[row], 0)
        cls = np.zeros((len(row), 3), dtype=np.int64)
        share = np.zeros((len(row), 3), dtype=np.float32)
        for rank in range(3):
            c = np.where(has, self.win_class[rank][row].astype(np.int64), 0)
            cls[:, rank] = np.where(c < self.n_classes, c, 0)  # foreign class ids count as none
            views = np.where(has, self.win_views[rank][row].astype(np.float32), 0.0)
            share[:, rank] = np.where(cls[:, rank] > 0, views / np.maximum(valid, 1), 0.0)
        return EvidenceRows(has, valid, cls, share)


def view_evidence(ctx: Context, reach_m: float) -> ViewEvidence | None:
    """The view evidence of ``ctx`` (cached per reach), or None when the score arrays carry none."""
    if any(key not in ctx.scores for key in EVIDENCE_KEYS):
        return None
    cache = ctx.shared.setdefault("view_evidence", {})
    key = round(float(reach_m), 6)
    if key not in cache:
        evidence = ViewEvidence(ctx, reach_m)
        cache[key] = evidence if evidence.own.any() else None
    return cache[key]
