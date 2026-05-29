"""Core dataset-construction workflow for SimPepBuilder."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from tqdm import tqdm

try:
    from .analysis_datasets import audit_dataset_sequences
    from .dataset_checking import DatasetSimilarityAudit
    from .io_utils import deduplicate_sequences, read_sequences, write_fasta
    from .negative_libraries import default_registry_path, resolve_negative_source
    from .peptide_similarity import PeptideSimilarity
except ImportError:  # pragma: no cover - direct script fallback
    from analysis_datasets import audit_dataset_sequences
    from dataset_checking import DatasetSimilarityAudit
    from io_utils import deduplicate_sequences, read_sequences, write_fasta
    from negative_libraries import default_registry_path, resolve_negative_source
    from peptide_similarity import PeptideSimilarity


@dataclass
class NegativeSamplingConfig:
    """Controls how negative samples are matched to positives."""

    length_delta: int = 1
    relaxed_length_delta: int = 5
    cationic_tolerance: float = 0.005
    hydrophobic_tolerance: float = 0.05
    aa_weight: float = 0.4
    physicochemical_weight: float = 0.4
    length_weight: float = 0.2


@dataclass
class OODSplitConfig:
    """Controls the OOD composition of the test negatives."""

    ood_ratio: float = 0.5
    min_per_bin_test: int = 2


@dataclass
class RedundancyControlConfig:
    """Controls similarity-based redundancy pruning."""

    enabled: bool = False
    max_redundant_ratio: float = 0.05


@dataclass
class BuildConfig:
    """Top-level configuration for dataset construction."""

    positive_source: str
    output_dir: str
    negative_source: Optional[str] = None
    peptide_type: Optional[str] = None
    negative_library_config: Optional[str] = None
    train_ratio: float = 0.8
    min_length: int = 5
    max_length: int = 100
    bin_size: int = 5
    random_seed: int = 42
    aa_threshold: float = 0.5
    phys_threshold: float = 0.5
    audit_length_gap: int = 5
    sim_scale_alpha: float = 10.0
    sim_cache_size: int = 300000
    sequence_column: str = "Sequence"
    label_column: str = "Label"
    positive_label: int = 1
    negative_label: int = 0
    negative_sampling: NegativeSamplingConfig = field(default_factory=NegativeSamplingConfig)
    ood_split: OODSplitConfig = field(default_factory=OODSplitConfig)
    redundancy: RedundancyControlConfig = field(default_factory=RedundancyControlConfig)


class DatasetBuilder:
    """Construct peptide datasets from a fixed positive set and a negative candidate pool."""

    CATIONIC = set("KRH")
    HYDROPHOBIC = set("AVLIMFWP")

    def __init__(self, config: BuildConfig):
        self.config = config
        random.seed(config.random_seed)
        np.random.seed(config.random_seed)

        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.similarity = PeptideSimilarity(
            cache_maxsize=config.sim_cache_size,
            scale_alpha=config.sim_scale_alpha,
            bin_size=config.bin_size,
        )
        self.audit = DatasetSimilarityAudit(
            self.similarity,
            aa_threshold=config.aa_threshold,
            phys_threshold=config.phys_threshold,
            length_gap=config.audit_length_gap,
        )
        self.length_bins = self._build_length_bins()

    def _build_length_bins(self) -> List[Tuple[int, int]]:
        bins: List[Tuple[int, int]] = []
        start = self.config.min_length
        while start <= self.config.max_length:
            bins.append((start, min(start + self.config.bin_size - 1, self.config.max_length)))
            start += self.config.bin_size
        return bins

    def _bin_index(self, sequence: str) -> int:
        length = len(sequence)
        if length < self.config.min_length or length > self.config.max_length:
            return -1
        return min((length - self.config.min_length) // self.config.bin_size, len(self.length_bins) - 1)

    def _bucket_sequences(self, sequences: Sequence[str]) -> Dict[int, List[str]]:
        buckets: Dict[int, List[str]] = {index: [] for index in range(len(self.length_bins))}
        for sequence in sequences:
            bucket_index = self._bin_index(sequence)
            if bucket_index >= 0:
                buckets[bucket_index].append(sequence)
        return buckets

    def _support_threshold(self) -> float:
        return min(self.audit.aa_th, self.audit.phys_th)

    def _sample_balanced_bins(
        self,
        sequences: Sequence[str],
        total: int,
        min_per_bin: int,
    ) -> List[str]:
        unique_sequences = deduplicate_sequences(sequences)
        if not unique_sequences or total <= 0:
            return []

        total = min(total, len(unique_sequences))
        buckets = self._bucket_sequences(unique_sequences)
        active_bins = [index for index, values in buckets.items() if values]
        if not active_bins:
            return []

        selected: List[str] = []
        remaining_by_bin: Dict[int, List[str]] = {}

        for bucket_index in active_bins:
            pool = list(buckets[bucket_index])
            random.shuffle(pool)
            guaranteed = pool[: min(min_per_bin, len(pool), max(total - len(selected), 0))]
            selected.extend(guaranteed)
            remaining_by_bin[bucket_index] = pool[len(guaranteed) :]

        selected = selected[:total]
        quota = total - len(selected)
        while quota > 0:
            total_remaining = sum(len(values) for values in remaining_by_bin.values())
            if total_remaining == 0:
                break
            added_this_round = 0
            for bucket_index in active_bins:
                pool = remaining_by_bin[bucket_index]
                if not pool or quota <= 0:
                    continue
                share = max(1, round(quota * len(pool) / total_remaining))
                share = min(share, len(pool), quota)
                selected.extend(pool[:share])
                remaining_by_bin[bucket_index] = pool[share:]
                quota -= share
                added_this_round += share
            if added_this_round == 0:
                break

        random.shuffle(selected)
        return selected[:total]

    def _select_component_subset_for_test(
        self,
        components: Sequence[Sequence[int]],
        target_test_size: int,
    ) -> List[int]:
        """Choose support-connected components whose total size is closest to the target test size."""
        total_size = sum(len(component) for component in components)
        reachable: Dict[int, List[int]] = {0: []}

        for component_index, component in enumerate(components):
            component_size = len(component)
            updates: Dict[int, List[int]] = {}
            for current_size, chosen_components in reachable.items():
                new_size = current_size + component_size
                if new_size in reachable or new_size in updates:
                    continue
                updates[new_size] = chosen_components + [component_index]
            reachable.update(updates)

        valid_sizes = [size for size in reachable if 0 < size < total_size]
        if not valid_sizes:
            return []

        best_size = min(
            valid_sizes,
            key=lambda size: (abs(size - target_test_size), abs(size - target_test_size) / max(target_test_size, 1), size),
        )
        return reachable[best_size]

    def _split_all_positives_by_ood_ratio(
        self,
        sequences: Sequence[str],
        train_ratio: float,
    ) -> Tuple[List[str], List[str]]:
        """Split positives so that the test set reaches the target OOD ratio relative to training."""
        unique_sequences = deduplicate_sequences(sequences)
        if not unique_sequences:
            return [], []
        if not 0.0 < train_ratio < 1.0:
            raise ValueError("--train-ratio must be between 0 and 1.")
        if len(unique_sequences) == 1:
            raise ValueError("At least two positive sequences are required for positive splitting.")

        buckets = self._bucket_sequences(unique_sequences)
        target_ood_ratio = self.config.ood_split.ood_ratio
        best_split: Optional[Tuple[List[str], List[str], float]] = None

        for _ in range(256):
            train_sequences: List[str] = []
            test_sequences: List[str] = []

            for bucket_index in range(len(self.length_bins)):
                pool = list(buckets[bucket_index])
                if not pool:
                    continue
                random.shuffle(pool)
                if len(pool) == 1:
                    train_count = 1 if train_ratio >= 0.5 else 0
                else:
                    train_count = int(round(len(pool) * train_ratio))
                    train_count = max(1, min(len(pool) - 1, train_count))
                train_sequences.extend(pool[:train_count])
                test_sequences.extend(pool[train_count:])

            if not train_sequences or not test_sequences:
                continue

            support_scores = self.audit.test_support_scores(train_sequences, test_sequences)
            ood_ratio = float(np.mean(support_scores < self._support_threshold())) if support_scores.size else 0.0

            if best_split is None or ood_ratio > best_split[2]:
                best_split = (list(train_sequences), list(test_sequences), ood_ratio)
            if ood_ratio >= target_ood_ratio:
                random.shuffle(train_sequences)
                random.shuffle(test_sequences)
                return train_sequences, test_sequences

        achieved_ratio = best_split[2] if best_split is not None else 0.0
        raise ValueError(
            "Positive split construction failed to reach the requested OOD ratio. "
            f"Target: {target_ood_ratio:.2f}, achieved best: {achieved_ratio:.2f}."
        )

    def _cationic_ratio(self, sequence: str) -> float:
        return sum(residue in self.CATIONIC for residue in sequence) / max(len(sequence), 1)

    def _hydrophobic_ratio(self, sequence: str) -> float:
        return sum(residue in self.HYDROPHOBIC for residue in sequence) / max(len(sequence), 1)

    def _length_score(self, reference: str, candidate: str) -> float:
        delta_limit = max(self.config.negative_sampling.relaxed_length_delta, 1)
        score = 1.0 - abs(len(reference) - len(candidate)) / delta_limit
        return float(np.clip(score, 0.0, 1.0))

    def _negative_candidates(
        self,
        positive_sequence: str,
        available_negatives: Sequence[str],
    ) -> List[str]:
        cfg = self.config.negative_sampling
        cationic_ratio = self._cationic_ratio(positive_sequence)
        hydrophobic_ratio = self._hydrophobic_ratio(positive_sequence)

        strict = [
            sequence
            for sequence in available_negatives
            if abs(len(sequence) - len(positive_sequence)) <= cfg.length_delta
            and abs(self._cationic_ratio(sequence) - cationic_ratio) <= cfg.cationic_tolerance
            and abs(self._hydrophobic_ratio(sequence) - hydrophobic_ratio) <= cfg.hydrophobic_tolerance
        ]
        if strict:
            return strict

        relaxed = [
            sequence
            for sequence in available_negatives
            if abs(len(sequence) - len(positive_sequence)) <= cfg.relaxed_length_delta
            and abs(self._cationic_ratio(sequence) - cationic_ratio) <= cfg.cationic_tolerance * 4
            and abs(self._hydrophobic_ratio(sequence) - hydrophobic_ratio) <= cfg.hydrophobic_tolerance * 2
        ]
        if relaxed:
            return relaxed

        length_only = [
            sequence
            for sequence in available_negatives
            if abs(len(sequence) - len(positive_sequence)) <= cfg.relaxed_length_delta
        ]
        base_candidates = length_only or list(available_negatives)
        if not base_candidates:
            return []

        aa_scores = self.similarity.batch_aa_similarity(list(base_candidates), positive_sequence)
        phys_scores = self.similarity.batch_phys_similarity(list(base_candidates), positive_sequence)
        filtered_candidates = [
            sequence
            for sequence, aa_score, phys_score in zip(base_candidates, aa_scores, phys_scores)
            if aa_score >= self.config.aa_threshold and phys_score >= self.config.phys_threshold
        ]

        return filtered_candidates or list(base_candidates)

    def _score_negative_candidates(
        self,
        positive_sequence: str,
        candidates: Sequence[str],
    ) -> np.ndarray:
        aa_scores = self.similarity.batch_aa_similarity(list(candidates), positive_sequence)
        phys_scores = self.similarity.batch_phys_similarity(list(candidates), positive_sequence)
        length_scores = np.array(
            [self._length_score(positive_sequence, candidate) for candidate in candidates],
            dtype=float,
        )
        cfg = self.config.negative_sampling
        weights = np.array(
            [cfg.aa_weight, cfg.physicochemical_weight, cfg.length_weight],
            dtype=float,
        )
        weights = weights / max(weights.sum(), 1e-12)
        return np.average(np.vstack([aa_scores, phys_scores, length_scores]), axis=0, weights=weights)

    def _match_negatives(
        self,
        positive_sequences: Sequence[str],
        negative_pool: Sequence[str],
    ) -> List[str]:
        positive_set = set(positive_sequences)
        available = deduplicate_sequences(sequence for sequence in negative_pool if sequence not in positive_set)
        matched: List[str] = []
        for positive_sequence in tqdm(positive_sequences, desc="Matching negatives", leave=False):
            if not available:
                break
            candidates = self._negative_candidates(positive_sequence, available)
            if not candidates:
                continue
            scores = self._score_negative_candidates(positive_sequence, candidates)
            selected = candidates[int(np.argmax(scores))]
            matched.append(selected)
            available.remove(selected)
        return matched

    def _partition_id_ood(
        self,
        reference_sequences: Sequence[str],
        candidate_sequences: Sequence[str],
    ) -> Tuple[List[str], List[str], np.ndarray]:
        reference_set = set(reference_sequences)
        clean_candidates = [
            sequence for sequence in deduplicate_sequences(candidate_sequences) if sequence not in reference_set
        ]
        if not clean_candidates:
            return [], [], np.array([], dtype=float)

        threshold = min(self.audit.aa_th, self.audit.phys_th)
        support_scores = self.audit.test_support_scores(list(reference_sequences), clean_candidates)
        id_sequences = [
            sequence for sequence, score in zip(clean_candidates, support_scores) if score >= threshold
        ]
        ood_sequences = [
            sequence for sequence, score in zip(clean_candidates, support_scores) if score < threshold
        ]
        return id_sequences, ood_sequences, support_scores

    def _negative_candidate_partitions(
        self,
        train_negatives: Sequence[str],
        negative_pool: Sequence[str],
    ) -> Tuple[List[str], List[str], Dict[str, float]]:
        id_candidates, ood_candidates, support_scores = self._partition_id_ood(train_negatives, negative_pool)
        threshold = self._support_threshold()
        achieved_ood_ratio = float(np.mean(support_scores < threshold)) if support_scores.size else 0.0
        report = {
            "requested_ood_ratio": self.config.ood_split.ood_ratio,
            "candidate_ood_ratio": achieved_ood_ratio,
            "id_candidates": len(id_candidates),
            "ood_candidates": len(ood_candidates),
        }
        return id_candidates, ood_candidates, report

    def _match_test_negatives(
        self,
        test_positives: Sequence[str],
        train_negatives: Sequence[str],
        negative_pool: Sequence[str],
    ) -> Tuple[List[str], Dict[str, float]]:
        id_candidates, ood_candidates, report = self._negative_candidate_partitions(
            train_negatives=train_negatives,
            negative_pool=negative_pool,
        )
        target_total = len(test_positives)
        required_ood = int(np.ceil(target_total * self.config.ood_split.ood_ratio))
        if len(ood_candidates) < required_ood:
            raise ValueError(
                "Test-negative construction failed to reach the requested OOD ratio because the OOD "
                f"candidate pool contains only {len(ood_candidates)} sequences, fewer than the required "
                f"{required_ood}."
            )

        selected_ood = self._sample_balanced_bins(
            ood_candidates,
            total=required_ood,
            min_per_bin=self.config.ood_split.min_per_bin_test,
        )
        if len(selected_ood) < required_ood:
            raise ValueError(
                "Test-negative construction failed because balanced OOD sampling could not provide "
                f"enough OOD negatives. Required: {required_ood}, sampled: {len(selected_ood)}."
            )

        remaining_needed = target_total - len(selected_ood)
        selected_set = set(selected_ood)
        remaining_pool = [
            sequence
            for sequence in deduplicate_sequences(ood_candidates + id_candidates)
            if sequence not in selected_set
        ]
        selected_remaining = self._sample_balanced_bins(
            remaining_pool,
            total=remaining_needed,
            min_per_bin=0,
        )

        matched = deduplicate_sequences(selected_ood + selected_remaining)
        report["requested_total"] = len(test_positives)
        report["actual_total"] = len(matched)
        report["achieved_ood_ratio"] = len(selected_ood) / max(len(matched), 1)
        if len(matched) < len(test_positives):
            raise ValueError(
                "Test-negative construction failed because the candidate pools did not contain enough "
                f"negatives to fill the requested test size of {len(test_positives)}."
            )
        return matched, report

    @staticmethod
    def _redundancy_report_to_dict(report: object) -> Dict[str, float]:
        if report is None:
            return {}
        return {
            "original_size": report.original_size,
            "filtered_size": report.filtered_size,
            "removed_count": report.removed_count,
            "removed_ratio": report.removed_ratio,
            "original_redundant_ratio": report.original_redundant_ratio,
            "filtered_redundant_ratio": report.filtered_redundant_ratio,
        }

    def _write_summary(self, report: Dict[str, object]) -> None:
        metrics = report["metrics"]
        lines = [
            "SimPepBuilder build summary",
            "=" * 48,
            f"peptide_type: {report['task']['peptide_type']}",
            f"positive_source: {report['task']['positive_source']}",
            f"negative_source: {report['task']['negative_source']}",
            "",
            "[Split sizes]",
            f"train_pos: {report['splits']['train_pos']}",
            f"train_neg: {report['splits']['train_neg']}",
            f"test_pos: {report['splits']['test_pos']}",
            f"test_neg: {report['splits']['test_neg']}",
            "",
            "[Core metrics]",
            f"length_overlap: {metrics['length_overlap']:.4f}",
            f"aa_similarity: {metrics['aa_similarity']:.4f}",
            f"physicochemical_similarity: {metrics['physicochemical_similarity']:.4f}",
            f"redundancy_ratio: {metrics['redundancy_ratio']:.4f}",
            f"exact_leakage_ratio: {metrics['exact_leakage_ratio']:.4f}",
            f"ood_ratio: {metrics['ood_ratio']:.4f}",
            "",
        ]
        with open(self.output_dir / "summary.txt", "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines))

    def build(self) -> Dict[str, object]:
        """Run the full dataset-construction pipeline."""
        cfg = self.config
        resolved_negative_source = resolve_negative_source(
            negative_source=cfg.negative_source,
            peptide_type=cfg.peptide_type,
            registry_path=cfg.negative_library_config,
        )

        positive_sequences = read_sequences(
            cfg.positive_source,
            expected_label=cfg.positive_label,
            sequence_column=cfg.sequence_column,
            label_column=cfg.label_column,
            min_length=cfg.min_length,
            max_length=cfg.max_length,
        )
        negative_pool = read_sequences(
            resolved_negative_source,
            expected_label=cfg.negative_label,
            sequence_column=cfg.sequence_column,
            label_column=cfg.label_column,
            min_length=cfg.min_length,
            max_length=cfg.max_length,
        )

        train_pos, test_pos = self._split_all_positives_by_ood_ratio(
            positive_sequences,
            train_ratio=cfg.train_ratio,
        )

        forbidden_negatives = set(train_pos) | set(test_pos)
        clean_negative_pool = [sequence for sequence in negative_pool if sequence not in forbidden_negatives]
        train_neg = self._match_negatives(train_pos, clean_negative_pool)
        if len(train_neg) < len(train_pos):
            raise ValueError(
                "Training-negative construction failed because the negative candidate pool did not contain "
                f"enough sequences satisfying the similarity constraints. Required: {len(train_pos)}, "
                f"matched: {len(train_neg)}."
            )

        redundancy_control: Dict[str, object] = {"enabled": cfg.redundancy.enabled}
        if cfg.redundancy.enabled and train_pos and train_neg:
            train_pos, train_neg, pair_report = self.audit.filter_balanced_pairs(
                train_pos,
                train_neg,
                max_redundant_ratio=cfg.redundancy.max_redundant_ratio,
            )
            redundancy_control["train_pairs"] = self._redundancy_report_to_dict(pair_report)

        test_neg_candidates = [
            sequence for sequence in clean_negative_pool if sequence not in set(train_neg)
        ]
        test_neg, negative_test_report = self._match_test_negatives(
            test_positives=test_pos,
            train_negatives=train_neg,
            negative_pool=test_neg_candidates,
        )

        write_fasta(train_pos, str(self.output_dir / "train_pos.fasta"), prefix="train_pos")
        write_fasta(train_neg, str(self.output_dir / "train_neg.fasta"), prefix="train_neg")
        write_fasta(test_pos, str(self.output_dir / "test_pos.fasta"), prefix="test_pos")
        write_fasta(test_neg, str(self.output_dir / "test_neg.fasta"), prefix="test_neg")

        audit_report = audit_dataset_sequences(
            train_pos=train_pos,
            train_neg=train_neg,
            test_pos=test_pos,
            test_neg=test_neg,
            random_seed=cfg.random_seed,
            sim_scale_alpha=cfg.sim_scale_alpha,
            sim_cache_size=cfg.sim_cache_size,
            aa_threshold=cfg.aa_threshold,
            phys_threshold=cfg.phys_threshold,
            length_gap=cfg.audit_length_gap,
            verbose=False,
        )

        metrics = {
            "length_overlap": float(audit_report["similarity"]["length_overlap"]),
            "aa_similarity": float(audit_report["similarity"]["aa_similarity"]),
            "physicochemical_similarity": float(audit_report["similarity"]["physicochemical_similarity"]),
            "redundancy_ratio": float(audit_report["redundancy"]["similarity_redundancy_ratio"]),
            "exact_leakage_ratio": float(audit_report["leakage"]["exact_leakage_ratio"]),
            "ood_ratio": float(audit_report["leakage"]["overall_ood_ratio"]),
        }

        build_report: Dict[str, object] = {
            "task": {
                "peptide_type": cfg.peptide_type or "custom",
                "positive_source": cfg.positive_source,
                "negative_source": resolved_negative_source,
                "train_ratio": cfg.train_ratio,
                "test_ratio": 1.0 - cfg.train_ratio,
            },
            "splits": {
                "train_pos": len(train_pos),
                "train_neg": len(train_neg),
                "test_pos": len(test_pos),
                "test_neg": len(test_neg),
            },
            "metrics": metrics,
            "negative_test_sampling": negative_test_report,
            "redundancy_control": redundancy_control,
            "audit": audit_report,
            "config": asdict(cfg),
        }

        with open(self.output_dir / "build_report.json", "w", encoding="utf-8") as handle:
            json.dump(build_report, handle, ensure_ascii=False, indent=2)
        self._write_summary(build_report)

        print(f"Length overlap                : {metrics['length_overlap']:.4f}")
        print(f"AA similarity                 : {metrics['aa_similarity']:.4f}")
        print(f"Physicochemical similarity    : {metrics['physicochemical_similarity']:.4f}")
        print(f"Redundancy ratio              : {metrics['redundancy_ratio']:.4f}")
        print(f"Exact leakage ratio           : {metrics['exact_leakage_ratio']:.4f}")
        print(f"OOD ratio                     : {metrics['ood_ratio']:.4f}")

        return build_report


def build_dataset(config: BuildConfig) -> Dict[str, object]:
    """Convenience wrapper around DatasetBuilder."""
    return DatasetBuilder(config).build()


def add_build_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register command-line arguments for dataset building."""
    parser.epilog = (
        "Examples:\n"
        "  simpepbuilder build --positive-source data\\amp_pos.fasta --negative-source raw_data\\amp_negative.fasta --output-dir outputs\\amp_run\n"
        "  simpepbuilder build --positive-source data\\cpp_pos.fasta --peptide-type cpp --negative-library-config negative_candidate_libraries.json --output-dir outputs\\cpp_run\n"
        "  simpepbuilder build --positive-source data\\custom_pos.fasta --negative-source data\\custom_neg.fasta --output-dir outputs\\custom_run --train-ratio 0.75\n"
    )

    io_group = parser.add_argument_group("Input and output")
    io_group.add_argument(
        "--positive-source",
        required=True,
        help="Positive sample file in FASTA or CSV format. The builder splits this file into train and test positives.",
    )
    io_group.add_argument(
        "--negative-source",
        default=None,
        help="Negative candidate file in FASTA or CSV format. Use this for one-off custom builds.",
    )
    io_group.add_argument(
        "--peptide-type",
        default=None,
        help="Peptide-task name used to resolve the negative candidate file from a registry.",
    )
    io_group.add_argument(
        "--negative-library-config",
        default=default_registry_path(),
        help="JSON file mapping peptide-task names to negative candidate files.",
    )
    io_group.add_argument(
        "--output-dir",
        required=True,
        help="Directory where the constructed dataset and reports will be written.",
    )
    io_group.add_argument("--sequence-column", default="Sequence", help="Sequence column name for CSV input.")
    io_group.add_argument("--label-column", default="Label", help="Label column name for CSV input.")
    io_group.add_argument("--positive-label", type=int, default=1, help="Positive label for CSV inputs.")
    io_group.add_argument("--negative-label", type=int, default=0, help="Negative label for CSV inputs.")

    size_group = parser.add_argument_group("Split and length controls")
    size_group.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Fraction of all provided positive samples assigned to the training split. The remaining positives are assigned to the test split.",
    )
    size_group.add_argument("--min-length", type=int, default=5, help="Minimum allowed peptide length.")
    size_group.add_argument("--max-length", type=int, default=100, help="Maximum allowed peptide length.")
    size_group.add_argument("--bin-size", type=int, default=5, help="Length-bin width used during sampling.")
    size_group.add_argument(
        "--min-per-bin-test",
        type=int,
        default=2,
        help="Minimum number of positives or negatives drawn from each occupied length bin for test subsets.",
    )

    similarity_group = parser.add_argument_group("Similarity, leakage, and OOD controls")
    similarity_group.add_argument("--aa-threshold", type=float, default=0.5, help="AA similarity threshold.")
    similarity_group.add_argument(
        "--phys-threshold",
        type=float,
        default=0.5,
        help="Physicochemical similarity threshold.",
    )
    similarity_group.add_argument(
        "--audit-length-gap",
        type=int,
        default=5,
        help="Maximum length difference allowed when searching for similar neighbors.",
    )
    similarity_group.add_argument(
        "--ood-ratio",
        type=float,
        default=0.5,
        help="Minimum required OOD ratio for the test positives and test negatives.",
    )
    similarity_group.add_argument(
        "--redundancy-threshold",
        type=float,
        default=None,
        help="If set, prune final train positive-negative pairs until the redundancy ratio is below this threshold.",
    )

    matching_group = parser.add_argument_group("Negative-matching controls")
    matching_group.add_argument("--neg-length-delta", type=int, default=1, help="Strict length gap for negative matching.")
    matching_group.add_argument(
        "--neg-relaxed-length-delta",
        type=int,
        default=5,
        help="Relaxed length gap used when strict matching yields no candidates.",
    )
    matching_group.add_argument(
        "--neg-cationic-tolerance",
        type=float,
        default=0.005,
        help="Tolerance on cationic-residue fraction.",
    )
    matching_group.add_argument(
        "--neg-hydrophobic-tolerance",
        type=float,
        default=0.05,
        help="Tolerance on hydrophobic-residue fraction.",
    )
    matching_group.add_argument(
        "--neg-aa-weight",
        type=float,
        default=0.4,
        help="Weight for AA similarity in training-negative ranking.",
    )
    matching_group.add_argument(
        "--neg-phys-weight",
        type=float,
        default=0.4,
        help="Weight for physicochemical similarity in training-negative ranking.",
    )
    matching_group.add_argument(
        "--neg-length-weight",
        type=float,
        default=0.2,
        help="Weight for length similarity in training-negative ranking.",
    )

    runtime_group = parser.add_argument_group("Runtime and reproducibility")
    runtime_group.add_argument("--random-seed", type=int, default=42, help="Random seed.")
    runtime_group.add_argument(
        "--sim-scale-alpha",
        type=float,
        default=10.0,
        help="Exponent applied to similarity scores.",
    )
    runtime_group.add_argument(
        "--sim-cache-size",
        type=int,
        default=300000,
        help="Maximum number of cached sequence-feature computations.",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> BuildConfig:
    """Create BuildConfig from parsed arguments."""
    redundancy_enabled = args.redundancy_threshold is not None
    return BuildConfig(
        positive_source=args.positive_source,
        output_dir=args.output_dir,
        negative_source=args.negative_source,
        peptide_type=args.peptide_type,
        negative_library_config=args.negative_library_config,
        train_ratio=args.train_ratio,
        min_length=args.min_length,
        max_length=args.max_length,
        bin_size=args.bin_size,
        random_seed=args.random_seed,
        aa_threshold=args.aa_threshold,
        phys_threshold=args.phys_threshold,
        audit_length_gap=args.audit_length_gap,
        sim_scale_alpha=args.sim_scale_alpha,
        sim_cache_size=args.sim_cache_size,
        sequence_column=args.sequence_column,
        label_column=args.label_column,
        positive_label=args.positive_label,
        negative_label=args.negative_label,
        negative_sampling=NegativeSamplingConfig(
            length_delta=args.neg_length_delta,
            relaxed_length_delta=args.neg_relaxed_length_delta,
            cationic_tolerance=args.neg_cationic_tolerance,
            hydrophobic_tolerance=args.neg_hydrophobic_tolerance,
            aa_weight=args.neg_aa_weight,
            physicochemical_weight=args.neg_phys_weight,
            length_weight=args.neg_length_weight,
        ),
        ood_split=OODSplitConfig(
            ood_ratio=args.ood_ratio,
            min_per_bin_test=args.min_per_bin_test,
        ),
        redundancy=RedundancyControlConfig(
            enabled=redundancy_enabled,
            max_redundant_ratio=args.redundancy_threshold if redundancy_enabled else 0.05,
        ),
    )


def run_build_from_args(args: argparse.Namespace) -> Dict[str, object]:
    """Execute dataset construction from argparse namespace."""
    return build_dataset(config_from_args(args))


def main(argv: Optional[List[str]] = None) -> Dict[str, object]:
    """Standalone command-line entry point."""
    parser = add_build_arguments(
        argparse.ArgumentParser(
            description="Build peptide datasets from user-provided positives and task-specific negative candidate libraries."
        )
    )
    args = parser.parse_args(argv)
    return run_build_from_args(args)


if __name__ == "__main__":
    main()
