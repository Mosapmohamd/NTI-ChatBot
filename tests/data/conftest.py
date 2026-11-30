import sys
from pathlib import Path

# make `data/` importable as top-level modules (nti_cleaner, cleaning_config)
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "data"))
