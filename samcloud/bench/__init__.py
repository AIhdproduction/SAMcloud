# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""Benchmark harness for candidate code/config states (round 5, P0.9).

Measures a project shadow (``*_bench``) on fixed metric sets and writes one comparable report per label:
quality scorecard, indoor / drone point fit, element counts, run time and code state.  ``--compare`` judges a
candidate against a reference and reports ``BETTER`` / ``EQUAL`` / ``WORSE`` with the regressed guard metrics.

Only the ``*_bench`` shadows and their ``reports/bench/`` are written; the source projects are never touched.
"""

from __future__ import annotations

__all__ = ["bench_ledger_path", "compare", "measure", "registry", "setup"]

BENCH_VERSION = 1
