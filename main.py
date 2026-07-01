"""Top-level entrypoint for the refactored Deep Weighted Monte Carlo project."""

from __future__ import annotations

from dataclasses import asdict

from src.pipeline import run_pipeline


def main() -> None:
    summary = run_pipeline("configs")
    print(asdict(summary))


if __name__ == "__main__":
    main()
