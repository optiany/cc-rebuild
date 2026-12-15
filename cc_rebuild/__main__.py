"""Allow `python -m cc_rebuild` execution."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
