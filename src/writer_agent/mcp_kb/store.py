"""Multi-brand knowledge base store with strict server-side scope enforcement."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from writer_agent.config import settings
from writer_agent.mcp_kb.retrieval_guard import (
    KnowledgeChunk,
    extract_exact_ids,
    guarded_search,
    tokenize,
)

_HEADING_RE = re.compile(r"^(#{1,4})\s+(.+?)\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_PK_CUE_RE = re.compile(r"(?:竞品|对比评测|竞品分析|友商|\bPK\b|\bvs\.?\b|横评)", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?;；])\s+|\n+")


@dataclass(frozen=True)
class BrandKnowledgeBase:
    brand_code: str
    brand_name: str
    boundaries: dict[str, Any]
    wiki_pages: dict[str, dict[str, str]]  # slug -> {title, content}
    chunks: tuple[KnowledgeChunk, ...]


def _is_table_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and s.count("|") >= 2


def _extract_chunk_keywords(heading_path: str, body: str, exact_ids: list[str], limit: int = 12) -> tuple[str, ...]:
    picked: list[str] = []
    seen: set[str] = set()
    for term in [*exact_ids, *tokenize(heading_path)]:
        t = term.strip()
        if len(t) >= 2 and t.lower() not in seen:
            seen.add(t.lower())
            picked.append(t)
        if len(picked) >= limit:
            return tuple(picked[:limit])
    for tok, _ in Counter(tok for tok in tokenize(body) if len(tok) >= 2).most_common(limit * 2):
        if tok.lower() not in seen:
            seen.add(tok.lower())
            picked.append(tok)
        if len(picked) >= limit:
            break
    return tuple(picked[:limit])


def _split_prose_sentences(text: str, max_chars: int) -> list[str]:
    cleaned = text.strip()
    if not cleaned or len(cleaned) <= max_chars:
        return [cleaned] if cleaned else []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
    parts: list[str] = []
    buf: list[str] = []
    buf_len = 0
    for sent in sentences:
        sep = 1 if buf else 0
        if buf and buf_len + sep + len(sent) > max_chars:
            parts.append("\n".join(buf))
            buf = [sent]
            buf_len = len(sent)
        else:
            buf.append(sent)
            buf_len += sep + len(sent)
    if buf:
        parts.append("\n".join(buf))
    return parts


def _split_markdown_sections(
    *,
    brand_code: str,
    source_type: str,
    doc_slug: str,
    raw_text: str,
    max_chars: int = 900,
    max_table_rows: int = 8,
) -> list[KnowledgeChunk]:
    """Structure-aware Markdown chunking: heading breadcrumbs, 8-row repeated table headers, PK isolation."""
    lines = (raw_text or "").splitlines()
    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[str, list[str]]] = []
    current_path = doc_slug
    buf: list[str] = []

    for line in lines:
        m = _HEADING_RE.match(line)
        if m:
            if any(ln.strip() for ln in buf):
                sections.append((current_path, buf))
                buf = []
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading_text))
            current_path = " > ".join(item[1] for item in heading_stack)
        else:
            buf.append(line)
    if any(ln.strip() for ln in buf):
        sections.append((current_path, buf))

    chunks: list[KnowledgeChunk] = []
    idx = 0

    for heading_path, sec_lines in sections:
        sec_is_pk = bool(_PK_CUE_RE.search(heading_path))
        blocks: list[tuple[str, list[str]]] = []
        prose_buf: list[str] = []
        i = 0
        while i < len(sec_lines):
            if (
                i + 1 < len(sec_lines)
                and _is_table_row(sec_lines[i])
                and _TABLE_SEP_RE.match(sec_lines[i + 1])
            ):
                if prose_buf:
                    blocks.append(("prose", prose_buf))
                    prose_buf = []
                tbl = [sec_lines[i], sec_lines[i + 1]]
                i += 2
                while i < len(sec_lines) and _is_table_row(sec_lines[i]):
                    tbl.append(sec_lines[i])
                    i += 1
                blocks.append(("table", tbl))
            else:
                prose_buf.append(sec_lines[i])
                i += 1
        if prose_buf:
            blocks.append(("prose", prose_buf))

        for kind, blk in blocks:
            if kind == "table":
                header, sep = blk[0].strip(), blk[1].strip()
                rows = [r.strip() for r in blk[2:] if r.strip()]
                if not rows:
                    continue
                bs = max(1, int(max_table_rows))
                total = (len(rows) + bs - 1) // bs
                for bi in range(total):
                    batch = rows[bi * bs : (bi + 1) * bs]
                    body = "\n".join([header, sep, *batch])
                    suffix = f" (表 {bi + 1}/{total})" if total > 1 else ""
                    content = f"[{heading_path}{suffix}]\n{body}"
                    is_pk = sec_is_pk or bool(_PK_CUE_RE.search(header))
                    eids = extract_exact_ids(content)
                    leaf = heading_path.split(" > ")[-1]
                    synth_q = tuple(
                        dict.fromkeys(
                            [f"{leaf}的具体参数与定价是什么？", *(f"{eid} 的详细规格是什么？" for eid in eids[:2])]
                        )
                    )
                    idx += 1
                    chunks.append(
                        KnowledgeChunk(
                            chunk_id=f"{brand_code}:{source_type}:{doc_slug}#s{idx}",
                            brand_code=brand_code,
                            source_type=source_type,
                            doc_slug=doc_slug,
                            title=f"{heading_path}{suffix}",
                            content=content,
                            exact_ids=tuple(eids),
                            heading_path=heading_path,
                            is_competitor_pk=is_pk,
                            keywords=_extract_chunk_keywords(heading_path, body, eids),
                            synthetic_questions=synth_q,
                        )
                    )
            else:
                prose_text = "\n".join(blk).strip()
                for pi, part in enumerate(_split_prose_sentences(prose_text, max_chars=max_chars), start=1):
                    total_parts = len(_split_prose_sentences(prose_text, max_chars=max_chars))
                    suffix = f" ({pi}/{total_parts})" if total_parts > 1 else ""
                    content = f"[{heading_path}{suffix}]\n{part}"
                    is_pk = sec_is_pk or bool(_PK_CUE_RE.search(part[:120]))
                    eids = extract_exact_ids(content)
                    leaf = heading_path.split(" > ")[-1]
                    synth_q = tuple(
                        dict.fromkeys(
                            [f"关于{leaf}的官方说明与边界是什么？", *(f"{eid} 的适用说明是什么？" for eid in eids[:2])]
                        )
                    )
                    idx += 1
                    chunks.append(
                        KnowledgeChunk(
                            chunk_id=f"{brand_code}:{source_type}:{doc_slug}#s{idx}",
                            brand_code=brand_code,
                            source_type=source_type,
                            doc_slug=doc_slug,
                            title=f"{heading_path}{suffix}",
                            content=content,
                            exact_ids=tuple(eids),
                            heading_path=heading_path,
                            is_competitor_pk=is_pk,
                            keywords=_extract_chunk_keywords(heading_path, part, eids),
                            synthetic_questions=synth_q,
                        )
                    )
    return chunks


class KnowledgeBaseStore:
    """Loads clean-room multi-brand knowledge bases from disk."""

    def __init__(self, root_dir: Path | None = None) -> None:
        self.root_dir = root_dir or settings.kb_path
        self._brands: dict[str, BrandKnowledgeBase] = {}
        self.reload()

    def reload(self) -> None:
        self._brands.clear()
        if not self.root_dir.exists():
            return
        for brand_dir in sorted(self.root_dir.iterdir()):
            if not brand_dir.is_dir():
                continue
            boundary_file = brand_dir / "boundaries.json"
            if not boundary_file.exists():
                continue
            boundaries = json.loads(boundary_file.read_text(encoding="utf-8"))
            brand_code = boundaries["brand_code"]
            brand_name = boundaries["brand_name"]
            wiki_pages: dict[str, dict[str, str]] = {}
            all_chunks: list[KnowledgeChunk] = []

            wiki_dir = brand_dir / "wiki"
            if wiki_dir.exists():
                for md_file in sorted(wiki_dir.glob("*.md")):
                    slug = md_file.stem
                    text = md_file.read_text(encoding="utf-8").strip()
                    first_h1 = next(
                        (ln[2:].strip() for ln in text.splitlines() if ln.startswith("# ")),
                        slug,
                    )
                    wiki_pages[slug] = {"slug": slug, "title": first_h1, "content": text}
                    all_chunks.extend(
                        _split_markdown_sections(
                            brand_code=brand_code,
                            source_type="wiki",
                            doc_slug=slug,
                            raw_text=text,
                        )
                    )

            docs_dir = brand_dir / "docs"
            if docs_dir.exists():
                for md_file in sorted(docs_dir.glob("*.md")):
                    slug = md_file.stem
                    text = md_file.read_text(encoding="utf-8").strip()
                    all_chunks.extend(
                        _split_markdown_sections(
                            brand_code=brand_code,
                            source_type="doc",
                            doc_slug=slug,
                            raw_text=text,
                        )
                    )

            self._brands[brand_code] = BrandKnowledgeBase(
                brand_code=brand_code,
                brand_name=brand_name,
                boundaries=boundaries,
                wiki_pages=wiki_pages,
                chunks=tuple(all_chunks),
            )

    def list_brands(self) -> list[dict[str, Any]]:
        return [
            {
                "brand_code": kb.brand_code,
                "brand_name": kb.brand_name,
                "industry": kb.boundaries.get("industry", ""),
                "target_audience": kb.boundaries.get("target_audience", ""),
                "tone": kb.boundaries.get("tone", ""),
                "wiki_count": len(kb.wiki_pages),
                "chunk_count": len(kb.chunks),
            }
            for kb in self._brands.values()
        ]

    def get_brand(self, brand_code: str) -> BrandKnowledgeBase:
        if brand_code not in self._brands:
            raise KeyError(f"Unknown brand_code: {brand_code}")
        return self._brands[brand_code]


class ScopedKnowledgeAccess:
    """Server-enforced tenant/brand scope guard.

    Tool arguments supplied by an LLM can NEVER override `bound_brand_code`.
    """

    def __init__(
        self,
        store: KnowledgeBaseStore,
        *,
        tenant_id: str,
        bound_brand_code: str,
        allowed_brands: set[str] | None = None,
    ) -> None:
        self.store = store
        self.tenant_id = tenant_id
        self.allowed_brands = allowed_brands or {bound_brand_code}
        if bound_brand_code not in self.allowed_brands:
            raise PermissionError(
                f"Tenant '{tenant_id}' is not authorized to access brand '{bound_brand_code}'"
            )
        self.bound_brand_code = bound_brand_code
        self.kb = store.get_brand(bound_brand_code)

    def _assert_not_overridden(self, requested_brand: str | None) -> None:
        if requested_brand and requested_brand.strip() != self.bound_brand_code:
            raise PermissionError(
                f"Scope guard blocked cross-brand override: requested '{requested_brand}', "
                f"bound strictly to '{self.bound_brand_code}'."
            )

    def get_brand_boundaries(self, *, requested_brand: str | None = None) -> dict[str, Any]:
        self._assert_not_overridden(requested_brand)
        return self.kb.boundaries

    def list_wiki_pages(self, *, requested_brand: str | None = None) -> list[dict[str, str]]:
        self._assert_not_overridden(requested_brand)
        return [
            {"slug": p["slug"], "title": p["title"]}
            for p in self.kb.wiki_pages.values()
        ]

    def read_wiki_page(
        self,
        slug: str,
        *,
        requested_brand: str | None = None,
    ) -> dict[str, Any]:
        self._assert_not_overridden(requested_brand)
        page = self.kb.wiki_pages.get(slug)
        if page is None:
            return {"error": f"Wiki page '{slug}' not found for brand '{self.bound_brand_code}'."}
        return {
            "brand_code": self.bound_brand_code,
            "slug": page["slug"],
            "title": page["title"],
            "content": page["content"],
            "exact_ids": extract_exact_ids(page["content"]),
        }

    def search_brand_facts(
        self,
        query: str,
        *,
        top_k: int = 5,
        requested_brand: str | None = None,
    ) -> dict[str, Any]:
        self._assert_not_overridden(requested_brand)
        # Strip any attempted prompt-injection brand override markers from the query audit
        result = guarded_search(query, self.kb.chunks, top_k=top_k)
        return {
            "brand_code": self.bound_brand_code,
            "query": query,
            "diagnostics": result.diagnostics,
            "hits": [
                {
                    "chunk_id": h.chunk.chunk_id,
                    "source_type": h.chunk.source_type,
                    "doc_slug": h.chunk.doc_slug,
                    "title": h.chunk.title,
                    "score": h.score,
                    "exact_id_hits": h.exact_id_hits,
                    "near_miss_ids": h.near_miss_ids,
                    "content": h.chunk.content,
                }
                for h in result.hits
            ],
        }

    def check_redlines(self, text: str) -> list[dict[str, str]]:
        """Deterministic regex redline check against official brand boundaries."""
        violations: list[dict[str, str]] = []
        for rule in self.kb.boundaries.get("redlines", []):
            match = re.search(rule["pattern"], text or "", flags=re.IGNORECASE)
            if match:
                violations.append(
                    {
                        "matched_text": match.group(0),
                        "pattern": rule["pattern"],
                        "reason": rule["reason"],
                    }
                )
        return violations


default_kb_store = KnowledgeBaseStore()
