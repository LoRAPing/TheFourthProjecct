import math
import re
from collections import Counter
from collections.abc import Sequence

from kant4.shared_model.types import Chunk

KEYWORD_PATTERN = re.compile(r"\w+")
TERM_FREQUENCY_SATURATION = 1.5
LENGTH_NORMALIZATION = 0.75
DOCUMENT_FREQUENCY_SMOOTHING = 0.5


def split_into_keywords(text: str) -> list[str]:
    return KEYWORD_PATTERN.findall(text.lower())


class Bm25KeywordIndex:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._term_counts = [
            Counter(split_into_keywords(chunk.text)) for chunk in chunks
        ]
        self._lengths = [sum(counts.values()) for counts in self._term_counts]
        self._average_length = (
            math.fsum(self._lengths) / len(self._lengths) if self._lengths else 0.0
        )
        self._document_frequencies = Counter(
            term for counts in self._term_counts for term in counts
        )

    def score_chunks(self, query_keywords: Sequence[str]) -> list[float]:
        unique_keywords = list(dict.fromkeys(query_keywords))
        return [
            self._calculate_score(chunk_index, unique_keywords)
            for chunk_index in range(len(self._term_counts))
        ]

    def _calculate_score(self, chunk_index: int, keywords: Sequence[str]) -> float:
        term_counts = self._term_counts[chunk_index]
        length_factor = self._calculate_length_factor(chunk_index)
        score = 0.0
        for keyword in keywords:
            term_frequency = term_counts.get(keyword, 0)
            if term_frequency:
                saturated_frequency = (
                    term_frequency
                    * (TERM_FREQUENCY_SATURATION + 1.0)
                    / (term_frequency + TERM_FREQUENCY_SATURATION * length_factor)
                )
                score += self._calculate_idf(keyword) * saturated_frequency
        return score

    def _calculate_length_factor(self, chunk_index: int) -> float:
        if not self._average_length:
            return 1.0
        relative_length = self._lengths[chunk_index] / self._average_length
        return 1.0 - LENGTH_NORMALIZATION + LENGTH_NORMALIZATION * relative_length

    def _calculate_idf(self, keyword: str) -> float:
        chunk_count = len(self._term_counts)
        document_frequency = self._document_frequencies[keyword]
        return math.log(
            1.0
            + (chunk_count - document_frequency + DOCUMENT_FREQUENCY_SMOOTHING)
            / (document_frequency + DOCUMENT_FREQUENCY_SMOOTHING)
        )
