"""Allow ``python -m samcloud.bench``."""

from __future__ import annotations

from samcloud.bench.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
