"""Module entrypoint enabling ``python -m automated_dungeon_master``."""

from __future__ import annotations

import sys

from automated_dungeon_master import dm_cli

if __name__ == "__main__":
    raise SystemExit(dm_cli.main(sys.argv[1:]))
