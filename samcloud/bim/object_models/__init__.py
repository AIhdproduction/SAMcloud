# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Registry of object fitters. Each fitter receives metric points and a footprint."""

from .sanitary import fit_bathtub, fit_cooktop, fit_kitchen_sink, fit_shower, fit_toilet, fit_washbasin

MODELS = {
    name: fitter
    for fitter, names in (
        (fit_toilet, ("toilet", "wc", "wc_wall", "wc_floor")),
        (fit_washbasin, ("washbasin", "lavabo", "waschbecken", "washstand", "hand basin", "vanity", "pedestal sink",
                         "countertop basin", "inset basin", "handwaschbecken", "waschtisch")),
        (fit_bathtub, ("bathtub", "badewanne")),
        (fit_shower, ("shower", "shower enclosure", "shower tray", "dusche")),
    )
    for name in names
}


def model_for(*labels):
    for value in labels:
        key = str(value or "").lower().split(" h=")[0].strip()
        if key in MODELS:
            return MODELS[key], key
    return None, ""
