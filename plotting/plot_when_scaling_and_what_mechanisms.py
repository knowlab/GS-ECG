#!/usr/bin/env python3
"""Generate locked-test manuscript Main Figure 3 (When) and Main Figure 4 (What).

Reads aggregate locked-test CSVs from ``results/locked_test_when_what_which/`` and writes
``gs_ecg_when_scaling.png`` and ``gs_ecg_what_mechanisms.png`` into ``results/figures_rendered/``
(or ``--out-dir``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PLOTTING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PLOTTING_DIR.parent
if str(PLOTTING_DIR) not in sys.path:
    sys.path.insert(0, str(PLOTTING_DIR))

import plot_fig3_when_scaling
import plot_fig4_what_mechanisms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "figures_rendered",
        help="Directory for rendered PNG outputs.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_fig3_when_scaling.build_figure(args.out_dir / "gs_ecg_when_scaling.png")
    plot_fig4_what_mechanisms.build_figure(args.out_dir / "gs_ecg_what_mechanisms.png", None)


if __name__ == "__main__":
    main()
