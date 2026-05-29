"""Concise dataset auditing for SimPepBuilder."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

try:
    from .dataset_checking import DatasetSimilarityAudit
    from .io_utils import load_labeled_train_test_paths
    from .peptide_similarity import PeptideSimilarity
except ImportError:  # pragma: no cover - direct script fallback
    from dataset_checking import DatasetSimilarityAudit
    from io_utils import load_labeled_train_test_paths
    from peptide_similarity import PeptideSimilarity


def audit_dataset_sequences(
    train_pos: List[str],
    train_neg: List[str],
    test_pos: List[str],
    test_neg: List[str],
    random_seed: int = 42,
    sim_scale_alpha: float = 10.0,
    sim_cache_size: int = 500000,
    aa_threshold: float = 0.5,
    phys_threshold: float = 0.5,
    length_gap: int = 5,
    verbose: bool = True,
) -> Dict:
    """Compute a concise audit summary for a train/test peptide dataset."""
    random.seed(random_seed)
    np.random.seed(random_seed)

    train_all = train_pos + train_neg
    test_all = test_pos + test_neg

    similarity = PeptideSimilarity(scale_alpha=sim_scale_alpha, cache_maxsize=sim_cache_size)
    audit = DatasetSimilarityAudit(
        similarity,
        aa_threshold=aa_threshold,
        phys_threshold=phys_threshold,
        length_gap=length_gap,
    )

    similarity_metrics = {
        "length_overlap": similarity.length_overlap_coefficient(
            [len(sequence) for sequence in train_pos],
            [len(sequence) for sequence in train_neg],
        )
        if train_pos and train_neg
        else 0.0,
        "aa_similarity": float(similarity.aa_similarity_dataset(train_pos, train_neg))
        if train_pos and train_neg
        else 0.0,
        "physicochemical_similarity": float(
            similarity.physicochemical_similarity_dataset(train_pos, train_neg)
        )
        if train_pos and train_neg
        else 0.0,
    }

    redundancy_stats = audit.redundancy_stats(train_all)
    overlap = set(train_all) & set(test_all)
    leakage_stats = audit.leakage_stats(train_all, test_all)

    results: Dict[str, object] = {
        "counts": {
            "train_pos": len(train_pos),
            "train_neg": len(train_neg),
            "test_pos": len(test_pos),
            "test_neg": len(test_neg),
        },
        "similarity": similarity_metrics,
        "redundancy": {
            "exact_redundancy_ratio": (len(train_all) - len(set(train_all))) / max(len(train_all), 1),
            "similarity_redundancy_ratio": redundancy_stats["redundant_ratio"],
        },
        "leakage": {
            "exact_leakage_ratio": len(overlap) / max(len(set(train_all)), 1),
            "overall_id_ratio": leakage_stats["id_ratio"],
            "overall_ood_ratio": leakage_stats["ood_ratio"],
        },
    }

    if verbose:
        print(f"Length overlap                : {results['similarity']['length_overlap']:.4f}")
        print(f"AA similarity                 : {results['similarity']['aa_similarity']:.4f}")
        print(
            f"Physicochemical similarity    : "
            f"{results['similarity']['physicochemical_similarity']:.4f}"
        )
        print(f"Redundancy ratio              : {results['redundancy']['similarity_redundancy_ratio']:.4f}")
        print(f"Exact leakage ratio           : {results['leakage']['exact_leakage_ratio']:.4f}")
        print(f"OOD ratio                     : {results['leakage']['overall_ood_ratio']:.4f}")

    return results


def audit_dataset(
    train_pos_path: str,
    train_neg_path: str,
    test_pos_path: str,
    test_neg_path: str,
    output_json: Optional[str] = None,
    random_seed: int = 42,
    sim_scale_alpha: float = 10.0,
    sim_cache_size: int = 500000,
    aa_threshold: float = 0.5,
    phys_threshold: float = 0.5,
    length_gap: int = 5,
    sequence_column: str = "Sequence",
    label_column: str = "Label",
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
    positive_label: int = 1,
    negative_label: int = 0,
    verbose: bool = True,
) -> Dict:
    """Load train/test files and compute a concise audit summary."""
    train_pos, train_neg, test_pos, test_neg = load_labeled_train_test_paths(
        train_pos_path=train_pos_path,
        train_neg_path=train_neg_path,
        test_pos_path=test_pos_path,
        test_neg_path=test_neg_path,
        sequence_column=sequence_column,
        label_column=label_column,
        positive_label=positive_label,
        negative_label=negative_label,
        min_length=min_length,
        max_length=max_length,
    )

    results = audit_dataset_sequences(
        train_pos=train_pos,
        train_neg=train_neg,
        test_pos=test_pos,
        test_neg=test_neg,
        random_seed=random_seed,
        sim_scale_alpha=sim_scale_alpha,
        sim_cache_size=sim_cache_size,
        aa_threshold=aa_threshold,
        phys_threshold=phys_threshold,
        length_gap=length_gap,
        verbose=verbose,
    )

    if output_json:
        output_path = Path(output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, ensure_ascii=False, indent=2)

    return results


def add_analysis_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register command-line arguments for concise dataset analysis."""
    parser.epilog = (
        "Examples:\n"
        "  simpepbuilder analyze --train-pos outputs\\run1\\train_pos.fasta --train-neg outputs\\run1\\train_neg.fasta --test-pos outputs\\run1\\test_pos.fasta --test-neg outputs\\run1\\test_neg.fasta\n"
        "  simpepbuilder analyze --train-pos train.csv --train-neg train.csv --test-pos test.csv --test-neg test.csv --output-json audit.json\n"
    )

    io_group = parser.add_argument_group("Input and output")
    io_group.add_argument("--train-pos", required=True, help="Training positive FASTA/CSV file.")
    io_group.add_argument("--train-neg", required=True, help="Training negative FASTA/CSV file.")
    io_group.add_argument("--test-pos", required=True, help="Test positive FASTA/CSV file.")
    io_group.add_argument("--test-neg", required=True, help="Test negative FASTA/CSV file.")
    io_group.add_argument("--output-json", default=None, help="Optional JSON report path.")
    io_group.add_argument("--sequence-column", default="Sequence", help="Sequence column name for CSV input.")
    io_group.add_argument("--label-column", default="Label", help="Label column name for CSV input.")
    io_group.add_argument("--min-length", type=int, default=None, help="Optional minimum sequence length.")
    io_group.add_argument("--max-length", type=int, default=None, help="Optional maximum sequence length.")
    io_group.add_argument("--positive-label", type=int, default=1, help="Positive label for CSV inputs.")
    io_group.add_argument("--negative-label", type=int, default=0, help="Negative label for CSV inputs.")

    similarity_group = parser.add_argument_group("Similarity and audit controls")
    similarity_group.add_argument("--aa-threshold", type=float, default=0.5, help="AA similarity threshold.")
    similarity_group.add_argument(
        "--phys-threshold",
        type=float,
        default=0.5,
        help="Physicochemical similarity threshold.",
    )
    similarity_group.add_argument(
        "--length-gap",
        type=int,
        default=5,
        help="Maximum length difference allowed when searching for similar neighbors.",
    )
    similarity_group.add_argument(
        "--sim-scale-alpha",
        type=float,
        default=10.0,
        help="Exponent applied to similarity scores.",
    )
    similarity_group.add_argument(
        "--sim-cache-size",
        type=int,
        default=500000,
        help="Maximum number of cached sequence-feature computations.",
    )

    runtime_group = parser.add_argument_group("Runtime and output controls")
    runtime_group.add_argument("--random-seed", type=int, default=42, help="Random seed.")
    runtime_group.add_argument("--quiet", action="store_true", help="Suppress console output.")
    return parser


def run_analysis_from_args(args: argparse.Namespace) -> Dict:
    """Execute concise analysis from argparse namespace."""
    return audit_dataset(
        train_pos_path=args.train_pos,
        train_neg_path=args.train_neg,
        test_pos_path=args.test_pos,
        test_neg_path=args.test_neg,
        output_json=args.output_json,
        random_seed=args.random_seed,
        sim_scale_alpha=args.sim_scale_alpha,
        sim_cache_size=args.sim_cache_size,
        aa_threshold=args.aa_threshold,
        phys_threshold=args.phys_threshold,
        length_gap=args.length_gap,
        sequence_column=args.sequence_column,
        label_column=args.label_column,
        min_length=args.min_length,
        max_length=args.max_length,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
        verbose=not args.quiet,
    )


def main(argv: Optional[List[str]] = None) -> Dict:
    """Standalone command-line entry point."""
    parser = add_analysis_arguments(
        argparse.ArgumentParser(description="Audit a peptide dataset and report the core similarity, redundancy, leakage, and OOD metrics.")
    )
    args = parser.parse_args(argv)
    return run_analysis_from_args(args)


if __name__ == "__main__":
    main()
