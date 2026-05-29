"""Sequence input and output helpers for SimPepBuilder."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def validate_input_path(path: str) -> Path:
    """Validate that an input path exists and points to a file."""
    source_path = Path(path)
    if not source_path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if not source_path.is_file():
        raise ValueError(f"Input path is not a file: {path}")
    return source_path


def clean_sequence(sequence: str) -> str:
    """Normalize a peptide sequence to uppercase standard amino acids only."""
    return "".join(
        residue for residue in str(sequence).strip().upper() if residue in STANDARD_AMINO_ACIDS
    )


def is_valid_sequence(
    sequence: str,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> bool:
    """Check whether a peptide sequence satisfies basic validity rules."""
    if not sequence:
        return False
    if any(residue not in STANDARD_AMINO_ACIDS for residue in sequence):
        return False
    if min_length is not None and len(sequence) < min_length:
        return False
    if max_length is not None and len(sequence) > max_length:
        return False
    return True


def deduplicate_sequences(sequences: Iterable[str]) -> List[str]:
    """Deduplicate sequences while preserving first occurrence order."""
    seen = set()
    unique: List[str] = []
    for sequence in sequences:
        if sequence in seen:
            continue
        seen.add(sequence)
        unique.append(sequence)
    return unique


def read_fasta(
    path: str,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> List[str]:
    """Read peptide sequences from a FASTA file."""
    sequences: List[str] = []
    current: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current:
                    sequence = clean_sequence("".join(current))
                    if is_valid_sequence(sequence, min_length=min_length, max_length=max_length):
                        sequences.append(sequence)
                current = []
                continue
            current.append(line)
        if current:
            sequence = clean_sequence("".join(current))
            if is_valid_sequence(sequence, min_length=min_length, max_length=max_length):
                sequences.append(sequence)
    return deduplicate_sequences(sequences)


def read_csv_sequences(
    path: str,
    sequence_column: str = "Sequence",
    label_column: str = "Label",
    expected_label: Optional[int] = None,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> List[str]:
    """Read peptide sequences from a CSV file."""
    sequences: List[str] = []
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {path}")
        missing = [name for name in (sequence_column, label_column) if name not in reader.fieldnames]
        if expected_label is not None and missing:
            raise ValueError(
                f"CSV file {path} is missing required columns: {', '.join(missing)}"
            )
        if sequence_column not in reader.fieldnames:
            raise ValueError(f"CSV file {path} is missing sequence column {sequence_column!r}")

        for row in reader:
            if expected_label is not None:
                label_value = row.get(label_column)
                if label_value is None:
                    continue
                try:
                    label_value = int(label_value)
                except ValueError:
                    continue
                if label_value != expected_label:
                    continue

            sequence = clean_sequence(row.get(sequence_column, ""))
            if is_valid_sequence(sequence, min_length=min_length, max_length=max_length):
                sequences.append(sequence)
    return deduplicate_sequences(sequences)


def read_sequences(
    path: str,
    expected_label: Optional[int] = None,
    sequence_column: str = "Sequence",
    label_column: str = "Label",
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> List[str]:
    """Read peptide sequences from FASTA or CSV based on file extension."""
    source_path = validate_input_path(path)
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        return read_csv_sequences(
            str(source_path),
            sequence_column=sequence_column,
            label_column=label_column,
            expected_label=expected_label,
            min_length=min_length,
            max_length=max_length,
        )
    return read_fasta(str(source_path), min_length=min_length, max_length=max_length)


def write_fasta(sequences: Sequence[str], path: str, prefix: str = "seq") -> None:
    """Write peptide sequences to a FASTA file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with open(destination, "w", encoding="utf-8") as handle:
        for index, sequence in enumerate(sequences, start=1):
            handle.write(f">{prefix}_{index}\n{sequence}\n")


def load_labeled_train_test_paths(
    train_pos_path: str,
    train_neg_path: str,
    test_pos_path: str,
    test_neg_path: str,
    sequence_column: str = "Sequence",
    label_column: str = "Label",
    positive_label: int = 1,
    negative_label: int = 0,
    min_length: Optional[int] = None,
    max_length: Optional[int] = None,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Load train and test splits from FASTA or CSV files."""
    train_pos = read_sequences(
        train_pos_path,
        expected_label=positive_label,
        sequence_column=sequence_column,
        label_column=label_column,
        min_length=min_length,
        max_length=max_length,
    )
    train_neg = read_sequences(
        train_neg_path,
        expected_label=negative_label,
        sequence_column=sequence_column,
        label_column=label_column,
        min_length=min_length,
        max_length=max_length,
    )
    test_pos = read_sequences(
        test_pos_path,
        expected_label=positive_label,
        sequence_column=sequence_column,
        label_column=label_column,
        min_length=min_length,
        max_length=max_length,
    )
    test_neg = read_sequences(
        test_neg_path,
        expected_label=negative_label,
        sequence_column=sequence_column,
        label_column=label_column,
        min_length=min_length,
        max_length=max_length,
    )
    return train_pos, train_neg, test_pos, test_neg
