# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Shipped library of adopted agent scripts (data, not imported code).

Layout: ``<kind>/<name>/script.py`` + ``meta.json`` (``kind`` = ``indoor`` | ``outdoor``), written by
``samcloud.assistant.scripts.export_adopted_to_repo``.  Every installation loads these scripts as adopted tools; they
still run only in the script sandbox and are checked statically before every run.  The exported metadata holds counts
only (projects, runs, mean score delta, accepted / rejected edits), never project names, paths or hashes.
"""
