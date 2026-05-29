"""Dataset redundancy and leakage utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np
from tqdm import tqdm

try:
    from .peptide_similarity import PeptideSimilarity
except ImportError:  # pragma: no cover - direct script fallback
    from peptide_similarity import PeptideSimilarity


@dataclass
class RedundancyFilterResult:
    """Summary returned by redundancy pruning helpers."""

    original_size: int
    filtered_size: int
    removed_count: int
    removed_ratio: float
    original_redundant_ratio: float
    filtered_redundant_ratio: float


class DatasetSimilarityAudit:
    """
    Dataset-level audit based on distributional similarity.

    This class is used to:
    1) Measure training set redundancy
    2) Measure train-test support overlap and ID/OOD composition
    3) Prune redundant sequences under explicit thresholds
    """

    def __init__(
        self,
        sim: PeptideSimilarity,
        aa_threshold: float = 0.5,
        phys_threshold: float = 0.5,
        length_gap: int = 5,
    ):
        self.sim = sim
        self.aa_th = aa_threshold
        self.phys_th = phys_threshold
        self.length_gap = length_gap

    def _group_indices_by_length(self, sequences: Sequence[str]) -> Dict[int, List[int]]:
        by_length: Dict[int, List[int]] = {}
        for index, sequence in enumerate(sequences):
            by_length.setdefault(len(sequence), []).append(index)
        return by_length

    @staticmethod
    def connected_components(graph: Sequence[Set[int]]) -> List[List[int]]:
        """Return connected components of an undirected graph."""
        visited = [False] * len(graph)
        components: List[List[int]] = []

        for start in range(len(graph)):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            component: List[int] = []
            while stack:
                node = stack.pop()
                component.append(node)
                for neighbor in graph[node]:
                    if visited[neighbor]:
                        continue
                    visited[neighbor] = True
                    stack.append(neighbor)
            components.append(sorted(component))
        return components

    def similarity_graph(
        self,
        sequences: Sequence[str],
        show_progress: bool = False,
    ) -> List[Set[int]]:
        """
        Build an undirected graph in which edges connect distributionally similar peptides.
        """
        graph: List[Set[int]] = [set() for _ in sequences]
        if len(sequences) <= 1:
            return graph

        by_length = self._group_indices_by_length(sequences)
        iterator = range(len(sequences))
        if show_progress:
            iterator = tqdm(iterator, total=len(sequences), desc="Similarity graph")

        for index in iterator:
            sequence = sequences[index]
            candidate_indices: List[int] = []
            for length in range(
                len(sequence) - self.length_gap,
                len(sequence) + self.length_gap + 1,
            ):
                for candidate_index in by_length.get(length, []):
                    if candidate_index > index:
                        candidate_indices.append(candidate_index)

            if not candidate_indices:
                continue

            candidate_sequences = [sequences[candidate_index] for candidate_index in candidate_indices]
            aa_scores = self.sim.batch_aa_similarity(candidate_sequences, sequence)
            phys_scores = self.sim.batch_phys_similarity(candidate_sequences, sequence)
            mask = (aa_scores >= self.aa_th) & (phys_scores >= self.phys_th)

            for candidate_index, is_neighbor in zip(candidate_indices, mask):
                if not is_neighbor:
                    continue
                graph[index].add(candidate_index)
                graph[candidate_index].add(index)

        return graph

    def support_graph(
        self,
        sequences: Sequence[str],
        threshold: float | None = None,
        show_progress: bool = False,
    ) -> List[Set[int]]:
        """
        Build an undirected graph in which edges connect samples whose support score exceeds the threshold.
        """
        graph: List[Set[int]] = [set() for _ in sequences]
        if len(sequences) <= 1:
            return graph

        if threshold is None:
            threshold = min(self.aa_th, self.phys_th)

        by_length = self._group_indices_by_length(sequences)
        iterator = range(len(sequences))
        if show_progress:
            iterator = tqdm(iterator, total=len(sequences), desc="Support graph")

        for index in iterator:
            sequence = sequences[index]
            candidate_indices: List[int] = []
            for length in range(
                len(sequence) - self.length_gap,
                len(sequence) + self.length_gap + 1,
            ):
                for candidate_index in by_length.get(length, []):
                    if candidate_index > index:
                        candidate_indices.append(candidate_index)

            if not candidate_indices:
                continue

            candidate_sequences = [sequences[candidate_index] for candidate_index in candidate_indices]
            aa_scores = self.sim.batch_aa_similarity(candidate_sequences, sequence)
            phys_scores = self.sim.batch_phys_similarity(candidate_sequences, sequence)
            support_scores = np.minimum(aa_scores, phys_scores)
            mask = support_scores >= threshold

            for candidate_index, is_neighbor in zip(candidate_indices, mask):
                if not is_neighbor:
                    continue
                graph[index].add(candidate_index)
                graph[candidate_index].add(index)

        return graph

    @staticmethod
    def _degrees_from_graph(graph: Sequence[Set[int]], active: Sequence[bool] | None = None) -> np.ndarray:
        if active is None:
            return np.array([len(neighbors) for neighbors in graph], dtype=int)

        degrees = np.zeros(len(graph), dtype=int)
        active_mask = np.array(active, dtype=bool)
        for index, neighbors in enumerate(graph):
            if not active_mask[index]:
                continue
            degrees[index] = sum(1 for neighbor in neighbors if active_mask[neighbor])
        return degrees

    @staticmethod
    def _redundant_ratio_from_degrees(degrees: np.ndarray, active: Sequence[bool] | None = None) -> float:
        if active is None:
            if degrees.size == 0:
                return 0.0
            return float(np.mean(degrees > 0))

        active_mask = np.array(active, dtype=bool)
        active_total = int(active_mask.sum())
        if active_total == 0:
            return 0.0
        return float(np.mean(degrees[active_mask] > 0))

    def redundancy_distribution(
        self,
        train_seqs: List[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """Count how many similar neighbors each training sample has."""
        graph = self.similarity_graph(train_seqs, show_progress=show_progress)
        return self._degrees_from_graph(graph)

    def redundancy_stats(self, train_seqs: List[str]) -> Dict:
        """Compute summary statistics of training redundancy."""
        neighbors = self.redundancy_distribution(train_seqs)
        if neighbors.size == 0:
            return {
                "train_size": 0,
                "redundant_ratio": 0.0,
                "avg_neighbors": 0.0,
                "p95_neighbors": 0.0,
            }

        return {
            "train_size": len(train_seqs),
            "redundant_ratio": float(np.mean(neighbors > 0)),
            "avg_neighbors": float(neighbors.mean()),
            "p95_neighbors": float(np.percentile(neighbors, 95)),
        }

    def filter_redundant_sequences(
        self,
        sequences: Sequence[str],
        max_redundant_ratio: float,
    ) -> Tuple[List[str], RedundancyFilterResult]:
        """
        Greedily remove high-degree sequences until the redundant ratio is below the target.
        """
        sequence_list = list(sequences)
        if not sequence_list:
            result = RedundancyFilterResult(0, 0, 0, 0.0, 0.0, 0.0)
            return [], result

        graph = self.similarity_graph(sequence_list)
        active = np.ones(len(sequence_list), dtype=bool)
        degrees = self._degrees_from_graph(graph, active)
        original_ratio = self._redundant_ratio_from_degrees(degrees, active)

        while np.any(active) and self._redundant_ratio_from_degrees(degrees, active) > max_redundant_ratio:
            active_indices = np.where(active)[0]
            active_degrees = degrees[active_indices]
            remove_index = int(active_indices[np.argmax(active_degrees)])
            active[remove_index] = False

            for neighbor in graph[remove_index]:
                if active[neighbor]:
                    degrees[neighbor] -= 1
            degrees[remove_index] = 0

        filtered_sequences = [sequence for index, sequence in enumerate(sequence_list) if active[index]]
        filtered_ratio = self._redundant_ratio_from_degrees(degrees, active)
        result = RedundancyFilterResult(
            original_size=len(sequence_list),
            filtered_size=len(filtered_sequences),
            removed_count=len(sequence_list) - len(filtered_sequences),
            removed_ratio=(len(sequence_list) - len(filtered_sequences)) / max(len(sequence_list), 1),
            original_redundant_ratio=original_ratio,
            filtered_redundant_ratio=filtered_ratio,
        )
        return filtered_sequences, result

    def filter_balanced_pairs(
        self,
        pos_sequences: Sequence[str],
        neg_sequences: Sequence[str],
        max_redundant_ratio: float,
    ) -> Tuple[List[str], List[str], RedundancyFilterResult]:
        """
        Prune positive-negative pairs together so that class balance is preserved.
        """
        pair_count = min(len(pos_sequences), len(neg_sequences))
        pos_list = list(pos_sequences[:pair_count])
        neg_list = list(neg_sequences[:pair_count])
        combined = pos_list + neg_list
        if not combined:
            result = RedundancyFilterResult(0, 0, 0, 0.0, 0.0, 0.0)
            return [], [], result

        graph = self.similarity_graph(combined)
        active = np.ones(len(combined), dtype=bool)
        degrees = self._degrees_from_graph(graph, active)
        original_ratio = self._redundant_ratio_from_degrees(degrees, active)

        while np.any(active) and self._redundant_ratio_from_degrees(degrees, active) > max_redundant_ratio:
            pair_scores: List[Tuple[int, int]] = []
            for pair_index in range(pair_count):
                pos_index = pair_index
                neg_index = pair_index + pair_count
                if not active[pos_index] or not active[neg_index]:
                    continue
                pair_scores.append((int(degrees[pos_index] + degrees[neg_index]), pair_index))

            if not pair_scores:
                break

            _, pair_to_remove = max(pair_scores)
            for remove_index in (pair_to_remove, pair_to_remove + pair_count):
                active[remove_index] = False
                for neighbor in graph[remove_index]:
                    if active[neighbor]:
                        degrees[neighbor] -= 1
                degrees[remove_index] = 0

        kept_pos = [sequence for index, sequence in enumerate(pos_list) if active[index]]
        kept_neg = [
            sequence
            for index, sequence in enumerate(neg_list, start=pair_count)
            if active[index]
        ]
        filtered_ratio = self._redundant_ratio_from_degrees(degrees, active)
        result = RedundancyFilterResult(
            original_size=len(combined),
            filtered_size=len(kept_pos) + len(kept_neg),
            removed_count=len(combined) - (len(kept_pos) + len(kept_neg)),
            removed_ratio=(len(combined) - (len(kept_pos) + len(kept_neg))) / max(len(combined), 1),
            original_redundant_ratio=original_ratio,
            filtered_redundant_ratio=filtered_ratio,
        )
        return kept_pos, kept_neg, result

    def test_support_scores(
        self,
        train_seqs: List[str],
        test_seqs: List[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """
        For each test sample, compute its maximum similarity to the training distribution.
        """
        scores = np.zeros(len(test_seqs), dtype=float)
        by_length = self._group_indices_by_length(train_seqs)

        iterator = enumerate(test_seqs)
        if show_progress:
            iterator = tqdm(
                iterator,
                total=len(test_seqs),
                desc="Test support",
            )

        for index, sequence in iterator:
            candidate_indices: List[int] = []
            for length in range(
                len(sequence) - self.length_gap,
                len(sequence) + self.length_gap + 1,
            ):
                candidate_indices.extend(by_length.get(length, []))

            if not candidate_indices:
                scores[index] = 0.0
                continue

            candidates = [train_seqs[candidate_index] for candidate_index in candidate_indices]
            aa_scores = self.sim.batch_aa_similarity(candidates, sequence)
            phys_scores = self.sim.batch_phys_similarity(candidates, sequence)
            scores[index] = float(np.max(np.minimum(aa_scores, phys_scores)))

        return scores

    def id_ood_stats(
        self,
        support_scores: np.ndarray,
        threshold: float,
    ) -> Dict:
        """Convert support scores into ID/OOD statistics."""
        if support_scores.size == 0:
            return {
                "test_size": 0,
                "id_count": 0,
                "ood_count": 0,
                "id_ratio": 0.0,
                "ood_ratio": 0.0,
            }

        id_mask = support_scores >= threshold
        return {
            "test_size": len(support_scores),
            "id_count": int(np.sum(id_mask)),
            "ood_count": int(np.sum(~id_mask)),
            "id_ratio": float(np.mean(id_mask)),
            "ood_ratio": float(np.mean(~id_mask)),
        }

    def leakage_stats(
        self,
        train_seqs: List[str],
        test_seqs: List[str],
        threshold: float | None = None,
    ) -> Dict:
        """Compute support-based ID/OOD statistics for a test set."""
        if threshold is None:
            threshold = min(self.aa_th, self.phys_th)

        support_scores = self.test_support_scores(train_seqs, test_seqs)
        return self.id_ood_stats(support_scores, threshold)
