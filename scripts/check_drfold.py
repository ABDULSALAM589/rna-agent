"""Print the configured DRfold preflight status."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from experiments.drfold_adapter import DRfoldAdapter


if __name__ == "__main__":
    adapter = DRfoldAdapter(get_settings())
    available, message = adapter.availability()
    print(f"DRfold ready: {'yes' if available else 'no'}")
    print(message)
    print(adapter.resource_note)
