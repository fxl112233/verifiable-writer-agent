"""Exact-ID anti-misattribution Retrieval Guard and CJK-aware lexical scorer.

Solves a classic enterprise RAG failure mode:
When a query references a structured certificate, SKU, or SLA identifier
(e.g. `ISO-27001-NC-2026` vs expired `ISO-27001-NC-2023`, or `NC-H20-8X` vs `NC-A800-8X`),
pure semantic/lexical similarity often returns sibling chunks with nearly identical prefixes.
This module extracts exact identifiers, boosts exact matches, penalizes mismatched sibling IDs,
and returns structured retrieval diagnostics for observability and fact-checking.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

# Matches structured IDs like ISO-27001-NC-2026, SOC2-T2-2026-8841, NC-H20-8X,
# LB-CB-01, SLA-99.95%, SC10631011500921, LAB-LB-2026-041, MLPS-3-BJ-202509.
EXACT_ID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"SLA-\d{2,3}(?:\.\d+)?%?"
    r"|[A-Z][A-Z0-9]{1,5}(?:-[A-Z0-9.]{1,12}){1,4}%?"
    r"|[A-Z]{2}\d{10,18}"
    r")(?![A-Za-z0-9])"
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.\-%]+|[\u4e00-\u9fff]")


def extract_exact_ids(text: str) -> list[str]:
    """Extract normalized exact identifiers preserving order without duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for match in EXACT_ID_PATTERN.finditer(text or ""):
        token = match.group(0).strip(".,;:()[]{}")
        if len(token) >= 4 and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _id_prefix(identifier: str) -> str:
    parts = identifier.split("-")
    return "-".join(parts[:-1]) if len(parts) >= 2 else identifier[:6]


def tokenize(text: str) -> list[str]:
    """CJK-unigram + bigram + ASCII word tokenizer for robust offline retrieval."""
    raw_tokens = _TOKEN_RE.findall((text or "").lower())
    tokens: list[str] = []
    cjk_run: list[str] = []
    for tok in raw_tokens:
        if len(tok) == 1 and "\u4e00" <= tok <= "\u9fff":
            tokens.append(tok)
            cjk_run.append(tok)
            if len(cjk_run) >= 2:
                tokens.append(cjk_run[-2] + cjk_run[-1])
        else:
            cjk_run.clear()
            tokens.append(tok)
    return tokens


@dataclass(frozen=True)
class KnowledgeChunk:
    chunk_id: str
    brand_code: str
    source_type: str  # "wiki" | "doc"
    doc_slug: str
    title: str
    content: str
    exact_ids: tuple[str, ...] = ()
    heading_path: str = ""
    is_competitor_pk: bool = False
    keywords: tuple[str, ...] = ()
    synthetic_questions: tuple[str, ...] = ()


@dataclass
class ScoredChunk:
    chunk: KnowledgeChunk
    score: float
    lexical_score: float
    exact_id_hits: list[str] = field(default_factory=list)
    near_miss_ids: list[str] = field(default_factory=list)


@dataclass
class RetrievalResult:
    hits: list[ScoredChunk]
    diagnostics: dict


def guarded_search(
    query: str,
    chunks: Sequence[KnowledgeChunk],
    *,
    top_k: int = 5,
    exclude_competitor_pk: bool = False,
) -> RetrievalResult:
    """Rank chunks using BM25-style lexical scoring + Exact-ID Retrieval Guard."""
    query_tokens = tokenize(query)
    query_ids = extract_exact_ids(query)
    query_prefixes = {_id_prefix(i): i for i in query_ids}

    active_chunks = [c for c in chunks if not (exclude_competitor_pk and c.is_competitor_pk)]

    if not active_chunks:
        return RetrievalResult(
            hits=[],
            diagnostics={
                "query_exact_ids": query_ids,
                "matched_exact_ids": [],
                "missing_exact_ids": query_ids,
                "near_miss_warnings": [],
                "candidate_chunks": 0,
                "excluded_competitor_pk": exclude_competitor_pk,
            },
        )

    doc_tokens = [
        tokenize(
            f"{c.title}\n{c.content}\n{' '.join(c.keywords)}\n{' '.join(c.synthetic_questions)}"
        )
        for c in active_chunks
    ]
    avg_len = sum(len(t) for t in doc_tokens) / max(1, len(doc_tokens))
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for tok in set(toks):
            df[tok] += 1

    n_docs = len(active_chunks)
    k1, b = 1.4, 0.75
    scored: list[ScoredChunk] = []
    all_matched_ids: set[str] = set()
    near_miss_warnings: list[str] = []

    for chunk, toks in zip(active_chunks, doc_tokens):
        tf = Counter(toks)
        doc_len = max(1, len(toks))
        bm25 = 0.0
        for qt in query_tokens:
            freq = tf.get(qt, 0)
            if freq == 0:
                continue
            idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
            denom = freq + k1 * (1.0 - b + b * (doc_len / max(1.0, avg_len)))
            bm25 += idf * (freq * (k1 + 1.0)) / denom

        exact_hits = [qid for qid in query_ids if qid in chunk.exact_ids]
        all_matched_ids.update(exact_hits)

        near_misses: list[str] = []
        for cid in chunk.exact_ids:
            pref = _id_prefix(cid)
            if pref in query_prefixes and cid != query_prefixes[pref]:
                near_misses.append(cid)
                warn = (
                    f"Chunk {chunk.chunk_id} contains sibling ID '{cid}' "
                    f"instead of requested '{query_prefixes[pref]}'"
                )
                if warn not in near_miss_warnings:
                    near_miss_warnings.append(warn)

        # Boost exact ID matches strongly; dampen chunks that only carry a sibling ID.
        guard_bonus = 8.0 * len(exact_hits)
        if near_misses and not exact_hits:
            guard_bonus -= 3.5 * len(near_misses)

        total_score = bm25 + guard_bonus
        if total_score > 0 or exact_hits:
            scored.append(
                ScoredChunk(
                    chunk=chunk,
                    score=round(total_score, 4),
                    lexical_score=round(bm25, 4),
                    exact_id_hits=exact_hits,
                    near_miss_ids=near_misses,
                )
            )

    scored.sort(key=lambda item: (len(item.exact_id_hits), item.score), reverse=True)
    top_hits = scored[: max(1, top_k)]
    missing_ids = [qid for qid in query_ids if qid not in all_matched_ids]

    return RetrievalResult(
        hits=top_hits,
        diagnostics={
            "query_exact_ids": query_ids,
            "matched_exact_ids": sorted(all_matched_ids),
            "missing_exact_ids": missing_ids,
            "near_miss_warnings": near_miss_warnings,
            "candidate_chunks": len(active_chunks),
            "excluded_competitor_pk": exclude_competitor_pk,
        },
    )
