# SPDX-License-Identifier: AGPL-3.0-only — SAMcloud (https://github.com/AIhdproduction/SAMcloud); attribution required, see ATTRIBUTION.md
"""3D line mapping: project photos + fixed COLMAP poses -> 3D line segments in the classified-cloud frame.

Own implementation (no LIMAP / JLinkage / learned matchers). Entry points: :func:`samcloud.lines3d.run.run_lines3d`,
the CLI ``python -m samcloud.lines3d --project <dir>`` and :func:`samcloud.lines3d.io.load_lines3d` for consumers.
"""

from samcloud.lines3d.io import load_lines3d

__all__ = ["load_lines3d"]
