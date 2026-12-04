"""Module entrypoint enabling `python -m cpabm ...`."""

from __future__ import annotations

from cpabm.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
