# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Object dossiers of the automatic AI review: per element and per unmodelled point cluster, the IFC attributes, the DXF
depiction, the point cloud (top view, section, fit numbers, shape), the 3D lines near it and several photos -- the
evidence the agent works through "point cloud + photos -> model -> DXF / IFC" (see :mod:`.build`)."""

from samcloud.assistant.dossier.adapters import Adapter, IndoorAdapter, Item, OutdoorAdapter, adapter_for
from samcloud.assistant.dossier.build import (DOSSIER_DIRECTORY, DossierBuilder, auto_splat_dossier, dossier_dir, dossier_root,
                                              load_dossier, problems_of, text_form)
from samcloud.assistant.dossier.clusters import canopy_candidate_item, canopy_candidates, cluster_item, public_row, unmodelled_clusters

__all__ = ["Adapter", "DOSSIER_DIRECTORY", "DossierBuilder", "IndoorAdapter", "Item", "OutdoorAdapter", "adapter_for",
           "auto_splat_dossier", "canopy_candidate_item", "canopy_candidates", "cluster_item", "dossier_dir",
           "dossier_root", "load_dossier", "problems_of", "public_row", "text_form", "unmodelled_clusters"]
