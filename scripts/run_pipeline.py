"""Run full end-to-end Deep Weighted Monte Carlo research pipeline."""

from __future__ import annotations

from dataclasses import asdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import run_pipeline


def main() -> None:
    summary = run_pipeline("configs")
    print(asdict(summary))


if __name__ == "__main__":
    main()
