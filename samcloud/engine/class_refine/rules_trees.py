# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Tree rule of the class refinement (outdoor): a whole tree is tree.

Kept apart from ``rules.py``; imported by it for the fixed rule order. Helpers of ``rules.py`` are imported inside the
function (``rules.py`` imports this module while it is being defined).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from samcloud.engine.class_refine.context import RefineContext


def rule_tree_whole(ctx: RefineContext, p: dict, report: dict) -> None:
    """R2b: the low branches and the inner crown of a tree are tree, not low vegetation.

    ``vegetation_split`` makes the low-vegetation points >= ``crown_min_hag`` above the support tree. Low branches below
    that line (and the crown parts SAM called low vegetation) stay low vegetation there. A low-vegetation point becomes
    tree when it (1) stands at least ``min_hag`` above the support surface (the grass skirt stays low), (2) lies in a
    ``cell_m`` column that has a crown (tree point >= ``crown_min_hag``) above it, at most ``gap_m`` under the crown
    base of that column (a larger gap is separate undergrowth that stays low vegetation) and (3) is connected to that
    crown through vegetation points (``link_voxel_m`` voxels), so it belongs to the tree. The crown base is the lowest
    tree point of the column; the crown columns are grown by ``margin_cells`` so the rim of the crown is covered."""
    from samcloud.engine.class_refine.rules import SkipRule, _Grid2D, support_height

    hag = support_height(ctx)
    if not np.isfinite(hag).any():
        raise SkipRule("no support surface")
    low_id, tree_id = ctx.cid(p.get("low_class", "low vegetation")), ctx.cid(p.get("tree_class", "tree"))
    trunk_id = ctx.cid(p.get("trunk_class", "tree trunk"))
    if low_id is None or tree_id is None:
        raise SkipRule("vegetation classes missing")
    crown_min = float(p.get("crown_min_hag", 2.0))
    min_hag = float(p.get("min_hag", 0.5))
    crown = ctx.mask([ctx.names[tree_id]]) & np.isfinite(hag) & (hag >= crown_min)
    if int(crown.sum()) < int(p.get("min_crown_points", 50)):
        raise SkipRule("no tree crown")
    grid = _Grid2D(ctx, float(p.get("cell_m", 0.5)), report, p.get("max_cells"))
    tree_pts = np.flatnonzero(ctx.mask([ctx.names[tree_id]]) & np.isfinite(hag) & (hag >= min_hag) & grid.inside)
    crown_cols = np.unique(grid.flat(np.flatnonzero(crown & grid.inside)))
    size = grid.shape[0] * grid.shape[1]
    base = np.full(size, np.inf)
    in_crown = np.isin(grid.flat(tree_pts), crown_cols)
    np.minimum.at(base, grid.flat(tree_pts[in_crown]), hag[tree_pts[in_crown]])
    base = base.reshape(grid.shape)
    margin = int(p.get("margin_cells", 1))
    if margin > 0:
        base = ndimage.minimum_filter(base, size=2 * margin + 1, mode="constant", cval=np.inf)
    veg_names = [ctx.names[i] for i in (low_id, tree_id, trunk_id) if i is not None]
    idx, comp, _size = ctx.components(ctx.mask(veg_names) & np.isfinite(hag), float(p.get("link_voxel_m", 0.3)))
    if len(idx) == 0:
        return
    crown_comp = np.zeros(int(comp.max()) + 1, dtype=bool)
    crown_comp[comp[crown[idx]]] = True
    column_base = base.ravel()[grid.flat(idx)]
    candidate = (ctx.labels[idx] == low_id) & grid.inside[idx] & (hag[idx] >= min_hag) & crown_comp[comp] \
        & np.isfinite(column_base) & (column_base - hag[idx] <= float(p.get("gap_m", 1.0)))
    report["crown_columns"] = int(len(crown_cols))
    report["low_to_tree"] = ctx.assign("tree_whole", idx[candidate], tree_id, report)
