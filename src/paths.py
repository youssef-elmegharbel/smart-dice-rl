"""Project folders, resolved from this file so scripts work from any working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"  # one JSON per (board, algorithm, seed) of the core experiments
FIGURES = ROOT / "figures"
