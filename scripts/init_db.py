"""Initialize local Phase 1 tables."""

import sys
from pathlib import Path

# Keep the documented ``python scripts/init_db.py`` entry point working even
# when Python does not automatically add the repository root to sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from database.session import init_db

if __name__ == "__main__":
    init_db()
    print("RNA-Agent database initialized.")
