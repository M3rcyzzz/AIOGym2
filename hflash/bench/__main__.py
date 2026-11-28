"""Entry point for `python -m hflash.bench`."""
import sys

from hflash.bench.cli import main

if __name__ == "__main__":
    sys.exit(main())
