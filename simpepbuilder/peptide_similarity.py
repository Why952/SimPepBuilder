import numpy as np
from typing import List
from scipy.special import rel_entr
from functools import lru_cache


class PeptideSimilarity:
    """
    Peptide similarity with unified scaled similarity output.

    All similarity scores returned by this class are:
      - in [0, 1]
      - close to 1 => highly similar
      - close to 0 => dissimilar
    """

    AA_LIST = list("ACDEFGHIKLMNPQRSTVWY")
    AA_INDEX = {aa: i for i, aa in enumerate(AA_LIST)}

    PHYSICOCHEMICAL_GROUPS = {
        "positive": set("KRH"),
        "negative": set("DE"),
        "hydrophobic": set("AVILMFW"),
        "polar": set("STNQ"),
        "aromatic": set("FWY"),
    }

    def __init__(
        self,
        pseudocount: float = 1e-6,
        bin_size: int = 5,
        cache_maxsize: int = 200000,
        scale_alpha: int = 10,   
    ):
        self.pseudocount = pseudocount
        self.bin_size = bin_size
        self.scale_alpha = scale_alpha

        # cache sequence features
        self.amino_acid_frequency = lru_cache(maxsize=cache_maxsize)(
            self.amino_acid_frequency
        )
        self.physicochemical_ratios = lru_cache(maxsize=cache_maxsize)(
            self.physicochemical_ratios
        )

    # internal scaling 
    def _scale_similarity(self, s: float) -> float:
        """
        Monotonic similarity scaling.
        Raw similarity s ∈ [0,1] → scaled similarity ∈ [0,1]
        """
        s = np.clip(s, 0.0, 1.0)
        return float(s ** self.scale_alpha)


    # length overlap
    def length_overlap_coefficient(
        self, pos_lengths: List[int], neg_lengths: List[int]
    ) -> float:
        if not pos_lengths or not neg_lengths:
            return 0.0

        max_len = max(max(pos_lengths), max(neg_lengths))
        bins = np.arange(0, max_len + self.bin_size, self.bin_size)

        pos_hist, _ = np.histogram(pos_lengths, bins=bins)
        neg_hist, _ = np.histogram(neg_lengths, bins=bins)

        pos_hist = pos_hist / (pos_hist.sum() + 1e-12)
        neg_hist = neg_hist / (neg_hist.sum() + 1e-12)

        return float(np.sum(np.minimum(pos_hist, neg_hist)))

    # amino acid similarity
    def amino_acid_frequency(self, seq: str) -> np.ndarray:
        freq = np.full(len(self.AA_LIST), self.pseudocount, dtype=float)
        for aa in seq:
            if aa in self.AA_INDEX:
                freq[self.AA_INDEX[aa]] += 1
        return freq / freq.sum()

    def jensen_shannon_divergence(self, p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        return 0.5 * np.sum(rel_entr(p, m)) + 0.5 * np.sum(rel_entr(q, m))

    def aa_composition_similarity(
        self, seq1: str, seq2: str, length_gap: int = 5
    ) -> float:
        if abs(len(seq1) - len(seq2)) > length_gap:
            return 0.0

        p = self.amino_acid_frequency(seq1)
        q = self.amino_acid_frequency(seq2)

        jsd = self.jensen_shannon_divergence(p, q)
        raw_sim = 1.0 - jsd / np.log(2)

        return self._scale_similarity(raw_sim)

    def batch_aa_similarity(
        self, seq_list: List[str], ref_seq: str
    ) -> np.ndarray:
        ref_freq = self.amino_acid_frequency(ref_seq)
        seq_freqs = np.array(
            [self.amino_acid_frequency(seq) for seq in seq_list]
        )

        m = 0.5 * (seq_freqs + ref_freq)
        jsd = (
            0.5 * rel_entr(seq_freqs, m).sum(axis=1)
            + 0.5 * rel_entr(ref_freq, m).sum(axis=1)
        )

        raw_sim = 1.0 - jsd / np.log(2)
        raw_sim = np.clip(raw_sim, 0.0, 1.0)

        return np.power(raw_sim, self.scale_alpha)

    def aa_similarity_dataset(
        self, seqs1: List[str], seqs2: List[str]
    ) -> float:
        f1 = np.array([self.amino_acid_frequency(s) for s in seqs1])
        f2 = np.array([self.amino_acid_frequency(s) for s in seqs2])

        p1 = f1.mean(axis=0)
        p2 = f2.mean(axis=0)

        jsd = self.jensen_shannon_divergence(p1, p2)
        raw_sim = 1.0 - jsd / np.log(2)

        return self._scale_similarity(raw_sim)


    # physicochemical similarity
    def physicochemical_ratios(self, seq: str) -> np.ndarray:
        ratios = np.zeros(len(self.PHYSICOCHEMICAL_GROUPS))
        L = max(len(seq), 1)

        for i, aa_set in enumerate(self.PHYSICOCHEMICAL_GROUPS.values()):
            ratios[i] = sum(aa in aa_set for aa in seq) / L

        return ratios

    def physicochemical_similarity(
        self, seq1: str, seq2: str, length_gap: int = 5
    ) -> float:
        if abs(len(seq1) - len(seq2)) > length_gap:
            return 0.0

        r1 = self.physicochemical_ratios(seq1)
        r2 = self.physicochemical_ratios(seq2)

        raw_sim = 1.0 - np.mean(np.abs(r1 - r2))
        return self._scale_similarity(raw_sim)

    def batch_phys_similarity(
        self, seq_list: List[str], ref_seq: str
    ) -> np.ndarray:
        ref_ratios = self.physicochemical_ratios(ref_seq)
        seq_ratios = np.array(
            [self.physicochemical_ratios(seq) for seq in seq_list]
        )

        raw_sim = 1.0 - np.abs(seq_ratios - ref_ratios).mean(axis=1)
        raw_sim = np.clip(raw_sim, 0.0, 1.0)

        return np.power(raw_sim, self.scale_alpha)

    def physicochemical_similarity_dataset(
        self, seqs1: List[str], seqs2: List[str]
    ) -> float:
        r1 = np.array([self.physicochemical_ratios(s) for s in seqs1]).mean(axis=0)
        r2 = np.array([self.physicochemical_ratios(s) for s in seqs2]).mean(axis=0)

        raw_sim = 1.0 - np.mean(np.abs(r1 - r2))
        return self._scale_similarity(raw_sim)
