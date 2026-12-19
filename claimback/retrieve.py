"""Retrieval over the bundled appeal knowledge base: BM25, vectors, or both.

The knowledge base is small and curated, so a dependency-free lexical ranker (BM25) is
fast, transparent and easy to evaluate. `VectorRetriever` and `HybridRetriever` share its
`search` / `for_denial` interface and are compared against it in
`evals/compare_retrievers.py`.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Protocol

from .models import DenialCategory, DenialExtraction, Passage, PlanType
from .states import normalize_state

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


# States with their own sections in state-rules.md; every other known state is routed to
# the general state insurance department section.
_STATE_TERMS: dict[str, str] = {
    "CA": "california dmhc department of managed health care independent medical review imr",
    "NY": "new york department of financial services dfs external appeal",
    "TX": "texas department of insurance tdi independent review organization iro",
}
_ANY_STATE_TERMS = "your state insurance department complaint"
STATE_RULES_FILE = "state-rules.md"


def section_state(source: str, heading: str) -> str | None:
    """The state a knowledge section is about ("California: ..." -> "CA"), or None."""
    if source != STATE_RULES_FILE or ":" not in heading:
        return None
    return normalize_state(heading.split(":", 1)[0])


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Chunk:
    source: str
    heading: str
    text: str


def _sections(path: Path) -> list[Chunk]:
    """One chunk per `## ` section of a markdown file."""
    chunks: list[Chunk] = []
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


# Remark codes (RARCs) are looked up by code, never ranked: ranked in, their Medicare and
# billing words crowded the core sections, and even left unranked they shifted BM25's term
# weights enough to move every other letter's results.
REMARK_CODES_FILE = "remark-codes.md"
MAX_REMARK_PASSAGES = 2
_REMARK_CODE = re.compile(r"\b(?:MA|M|N)\d{1,3}\b")


def load_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """The ranked knowledge base: every section except the remark codes."""
    return [
        chunk
        for path in sorted(directory.glob("*.md"))
        if path.name != REMARK_CODES_FILE
        for chunk in _sections(path)
    ]


@cache
def remark_sections(directory: Path = KNOWLEDGE_DIR) -> dict[str, Chunk]:
    """Remark code -> its knowledge-base section ("N130 plan benefit ..." -> "N130")."""
    return {c.heading.split()[0]: c for c in _sections(directory / REMARK_CODES_FILE)}


def remark_codes_in(text: str) -> list[str]:
    """Remark codes written in the text that the knowledge base explains, in order, once.

    Only codes with their own section count, so an "N1" in an address adds nothing.
    """
    known = remark_sections()
    return list(dict.fromkeys(m for m in _REMARK_CODE.findall(text) if m in known))


def denial_query(extraction: DenialExtraction) -> str:
    """The search query for a denial: its own words plus terms for its category and plan."""
    return " ".join(
        filter(
            None,
            [
                extraction.denial_reason_text,
                extraction.denial_reason_code,
                extraction.service_description,
                _CATEGORY_TERMS[extraction.denial_category],
                _PLAN_TERMS[extraction.plan_type],
                "urgent expedited appeal 72 hours" if extraction.is_urgent else None,
                _STATE_TERMS.get(extraction.state or "", _ANY_STATE_TERMS)
                if extraction.state
                else None,
            ],
        )
    )


def _passages(chunks: list[Chunk], scored: list[tuple[float, int]], k: int) -> list[Passage]:
    """Turn (score, chunk index) pairs, best first, into numbered passages."""
    return [
        Passage(
            id=f"S{rank}",
            source=chunks[i].source,
            heading=chunks[i].heading,
            text=chunks[i].text,
            score=round(s, 3),
        )
        for rank, (s, i) in enumerate(scored[:k], start=1)
    ]


class BaseRetriever:
    """What the pipeline needs from a retriever: ranked passages for a denial."""

    chunks: list[Chunk]

    def search(self, query: str, k: int = 5) -> list[Passage]:
        raise NotImplementedError

    def for_denial(
        self, extraction: DenialExtraction, k: int = 6, remark_codes: Sequence[str] = ()
    ) -> list[Passage]:
        """The top `k` ranked passages for a denial, then the sections for up to
        `MAX_REMARK_PASSAGES` of its remark codes (RARCs read from the letter itself).

        Remark sections are added after the ranked ones, so they never push out a core
        section such as the one that sets the appeal deadline.
        """
        ranked = self.search(denial_query(extraction), k=len(self.chunks))
        # Another state's rules are never right for this letter, however well they match.
        kept = [p for p in ranked if section_state(p.source, p.heading) in (None, extraction.state)]
        chosen = kept[:k]
        sections = remark_sections()
        for code in list(dict.fromkeys(remark_codes))[:MAX_REMARK_PASSAGES]:
            if c := sections.get(code):
                chosen.append(Passage(id="", source=c.source, heading=c.heading, text=c.text))
        return [p.model_copy(update={"id": f"S{i}"}) for i, p in enumerate(chosen, start=1)]


class Retriever(BaseRetriever):
    """BM25 over the knowledge base: the default retriever."""

    name = "bm25"

    def __init__(self, chunks: list[Chunk] | None = None, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.k1, self.b = k1, b
        # Headings are counted twice: they are short and highly informative.
        self._docs = [Counter(tokenize(f"{c.heading} {c.heading} {c.text}")) for c in self.chunks]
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
        return _passages(self.chunks, scored, k)


class Embedder(Protocol):
    model: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _unit(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class VectorRetriever(BaseRetriever):
    """Cosine similarity between embedded sections and the embedded query.

    The knowledge base has a few dozen sections, so an exact in-memory scan is instant;
    a vector database would only add a moving part.
    """

    name = "vector"

    def __init__(self, embedder: Embedder, chunks: list[Chunk] | None = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        self.embedder = embedder
        texts = [f"{c.heading}\n{c.text}" for c in self.chunks]
        self._vectors = [_unit(v) for v in embedder.embed_documents(texts)] if texts else []

    def search(self, query: str, k: int = 5) -> list[Passage]:
        q = _unit(self.embedder.embed_query(query))
        scored = [
            (sum(a * b for a, b in zip(q, v, strict=True)), i) for i, v in enumerate(self._vectors)
        ]
        scored.sort(key=lambda x: (-x[0], x[1]))
        return _passages(self.chunks, scored, k)


class HybridRetriever(BaseRetriever):
    """Reciprocal rank fusion of BM25 and vector rankings.

    RRF adds 1 / (rrf_k + rank) from each ranking. It needs no score calibration between
    the two retrievers, and rrf_k = 60 is the value from the original paper
    (Cormack et al., 2009), not tuned here.
    """

    name = "hybrid"

    def __init__(self, lexical: Retriever, vector: VectorRetriever, rrf_k: int = 60):
        if lexical.chunks != vector.chunks:
            raise ValueError("Both retrievers must index the same chunks")
        self.chunks = lexical.chunks
        self.lexical, self.vector, self.rrf_k = lexical, vector, rrf_k
        self._index = {(c.source, c.heading): i for i, c in enumerate(self.chunks)}

    def search(self, query: str, k: int = 5) -> list[Passage]:
        fused: dict[int, float] = {}
        n = len(self.chunks)
        for ranking in (self.lexical.search(query, k=n), self.vector.search(query, k=n)):
            for rank, p in enumerate(ranking, start=1):
                i = self._index[(p.source, p.heading)]
                fused[i] = fused.get(i, 0.0) + 1 / (self.rrf_k + rank)
        scored = sorted(((s, i) for i, s in fused.items()), key=lambda x: (-x[0], x[1]))
        return _passages(self.chunks, scored, k)
