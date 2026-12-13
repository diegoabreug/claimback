"""Dependency-free BM25 retrieval over the bundled appeal knowledge base.

The knowledge base is small and curated, so a lexical ranker is fast, transparent and
easy to evaluate. The `Retriever` interface keeps the door open for a vector store.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .models import DenialCategory, DenialExtraction, Passage, PlanType

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"

_STOP = set(
    "a an and are as at be by for from has have if in is it its of on or that the this to "
    "was were will with you your we our not no can may".split()
)

# Extra query terms so a terse denial reason still reaches the right guidance.
_CATEGORY_TERMS: dict[DenialCategory, str] = {
    DenialCategory.MEDICAL_NECESSITY: "medical necessity letter of medical necessity criteria",
    DenialCategory.PRIOR_AUTHORIZATION: "prior authorization retroactive authorization",
    DenialCategory.OUT_OF_NETWORK: "out-of-network surprise billing no surprises act emergency",
    DenialCategory.CODING_ERROR: "coding error corrected claim modifier diagnosis code",
    DenialCategory.NOT_COVERED: "not covered exclusion benefit plan document",
    DenialCategory.TIMELY_FILING: "timely filing time limit provider",
    DenialCategory.EXPERIMENTAL: "experimental investigational clinical evidence",
    DenialCategory.OTHER: "appeal",
}

_PLAN_TERMS: dict[PlanType, str] = {
    # "deadline 180 days" reaches the section that sets the appeal deadline; without it,
    # "external review" outranked it and the letter lost its source for the deadline.
    PlanType.EMPLOYER: (
        "employer group health plan job-based erisa internal appeal deadline 180 days "
        "external review"
    ),
    PlanType.ACA_MARKETPLACE: (
        "marketplace individual plan internal appeal deadline 180 days external review"
    ),
    PlanType.MEDICARE_ADVANTAGE: "medicare advantage reconsideration",
    PlanType.MEDICAID: "medicaid fair hearing",
    PlanType.UNKNOWN: "internal appeal",
}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def load_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """Split each markdown file into one chunk per `## ` section."""
    chunks: list[Chunk] = []
    for path in sorted(directory.glob("*.md")):
        current_heading, buf = None, []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("## "):
                if current_heading and buf:
                    chunks.append(Chunk(path.name, current_heading, "\n".join(buf).strip()))
                current_heading, buf = line[3:].strip(), []
            elif current_heading is not None:
                buf.append(line)
        if current_heading and buf:
            chunks.append(Chunk(path.name, current_heading, "\n".join(buf).strip()))
    return chunks


class Retriever:
    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        # Headings are counted twice: they are short and highly informative.
        self._docs = [
            Counter(tokenize(f"{c.heading} {c.heading} {c.text}")) for c in self.chunks
        ]
        self._lens = [sum(d.values()) for d in self._docs]
        self._avg = sum(self._lens) / max(len(self._lens), 1)
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(d.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[Passage]:
        terms = tokenize(query)
        scored: list[tuple[float, int]] = []
        for i, doc in enumerate(self._docs):
            s = 0.0
            for t in terms:
                if t not in doc:
                    continue
                tf = doc[t]
                denom = tf + self.k1 * (1 - self.b + self.b * self._lens[i] / self._avg)
                s += self._idf[t] * tf * (self.k1 + 1) / denom
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [
            Passage(
                id=f"S{rank}",
                source=self.chunks[i].source,
                heading=self.chunks[i].heading,
                text=self.chunks[i].text,
                score=round(s, 3),
            )
            for rank, (s, i) in enumerate(scored[:k], start=1)
        ]

    def for_denial(self, extraction: DenialExtraction, k: int = 6) -> list[Passage]:
        query = " ".join(
            filter(
                None,
                [
                    extraction.denial_reason_text,
                    extraction.denial_reason_code,
                    extraction.service_description,
                    _CATEGORY_TERMS[extraction.denial_category],
                    _PLAN_TERMS[extraction.plan_type],
                    "urgent expedited appeal 72 hours" if extraction.is_urgent else None,
                ],
            )
        )
        return self.search(query, k=k)
