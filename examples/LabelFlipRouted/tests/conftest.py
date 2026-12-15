import os
import sys
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent.parent
for p in (str(EXAMPLES), str(EXAMPLES / "LabelFlip")):
    if p not in sys.path:
        sys.path.insert(0, p)
