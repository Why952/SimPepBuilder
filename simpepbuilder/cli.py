"""Unified command-line interface for SimPepBuilder."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .analysis_datasets import add_analysis_arguments, run_analysis_from_args
from .build import add_build_arguments, run_build_from_args


class RichHelpFormatter(argparse.ArgumentDefaultsHelpFormatter, argparse.RawTextHelpFormatter):
    """Help formatter that preserves line breaks and shows default values."""


MAIN_EPILOG = """Examples:
  simpepbuilder build --positive-source data\\amp_pos.fasta --negative-source raw_data\\amp_negative.fasta --output-dir outputs\\amp_run
  simpepbuilder build --positive-source data\\cpp_pos.fasta --peptide-type cpp --negative-library-config negative_candidate_libraries.json --output-dir outputs\\cpp_run
  simpepbuilder analyze --train-pos outputs\\amp_run\\train_pos.fasta --train-neg outputs\\amp_run\\train_neg.fasta --test-pos outputs\\amp_run\\test_pos.fasta --test-neg outputs\\amp_run\\test_neg.fasta
"""


def main(argv: Optional[List[str]] = None):
    """Run the top-level SimPepBuilder CLI."""
    parser = argparse.ArgumentParser(
        prog="simpepbuilder",
        description=(
            "SimPepBuilder focuses on peptide-dataset construction.\n"
            "  build    Construct a dataset from user-provided positives and a task-specific\n"
            "           negative candidate library under explicit OOD-ratio control.\n"
            "  analyze  Optionally audit an existing train/test split and report only the\n"
            "           core similarity, redundancy, leakage, and OOD metrics."
        ),
        epilog=MAIN_EPILOG,
        formatter_class=RichHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True, metavar="{build,analyze}")

    build_parser = subparsers.add_parser(
        "build",
        help="Construct a dataset.",
        description=(
            "Build a peptide dataset from a fixed positive set and a negative candidate pool.\n\n"
            "Workflow summary:\n"
            "  1. Load positives supplied by the user.\n"
            "  2. Split positives into train and test while enforcing a minimum test OOD ratio.\n"
            "  3. Match train negatives from the chosen negative candidate library.\n"
            "  4. Sample test negatives independently while enforcing a minimum test OOD ratio.\n"
            "  5. Report only the core similarity, redundancy, leakage, and OOD metrics."
        ),
        formatter_class=RichHelpFormatter,
    )
    add_build_arguments(build_parser)

    analysis_parser = subparsers.add_parser(
        "analyze",
        help="Optionally audit an existing dataset.",
        description=(
            "Optionally audit an existing peptide train/test split and report only the core metrics.\n\n"
            "Reported metrics:\n"
            "  - length overlap\n"
            "  - amino-acid similarity\n"
            "  - physicochemical similarity\n"
            "  - redundancy ratio\n"
            "  - exact leakage ratio\n"
            "  - OOD ratio"
        ),
        formatter_class=RichHelpFormatter,
    )
    add_analysis_arguments(analysis_parser)

    args = parser.parse_args(argv)
    if args.command == "build":
        return run_build_from_args(args)
    if args.command == "analyze":
        return run_analysis_from_args(args)
    raise ValueError(f"Unsupported command: {args.command}")
