"""DATA-00 (issue #56): see `docs/data_handling.md`.

Usage: ``uv run python scripts/fetch_dataset.py --help``
"""

import sys

from running_contact_validation.datasets.cli import fetch_main

if __name__ == "__main__":
    sys.exit(fetch_main())
