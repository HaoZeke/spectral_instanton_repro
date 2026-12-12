#!/usr/bin/env python3
"""Replay the synthetic Hill-prefactor measurements.

    python3 run_study.py

Writes results/measurements.json, results/REPORT.md and, when stdout is
redirected by the caller, a log beside them. Uses only NumPy and SciPy.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from hillpref.study import main


if __name__ == "__main__":
    main()
