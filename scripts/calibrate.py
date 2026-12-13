"""Calibrate confidence decisions using only frozen development queries."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.calibrator import calibrate
from src.utils.helpers import json_safe


if __name__ == "__main__":
    summary = calibrate(ROOT)
    print(json.dumps(json_safe(summary), indent=2))
