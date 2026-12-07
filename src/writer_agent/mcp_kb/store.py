"""Multi-brand knowledge base store with strict server-side scope enforcement."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from writer_agent.config import settings
from writer_agent.mcp_kb.retrieval_guard import (
    KnowledgeChunk,
    extract_exact_ids,
    guarded_search,
)


@dataclass(frozen=True)
class BrandKnowledgeBase:
    brand_code: str
    brand_name: str
    boundaries: dict[str, Any]
    wiki_pages: dict[str, dict[str, str]]  # slug -> {title, content}
    chunks: tuple[KnowledgeChunk, ...]


def _split_markdown_sections(
    *,
    brand_code: str,
    source_type: str,
    doc_slug: str,
    raw_text: str,
) -> list[KnowledgeChunk]:
    """Chunk markdown by headings while keeping tables and IDs intact."""
    lines = raw_text.splitlines()
    doc_title = doc_slug
    sections: list[tuple[str, list[str]]] = []
    current_title = doc_slug
    buf: list[str] = []

    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            if buf:
                sections.append((current_title, buf))
                buf = []
            current_title = doc_title
            buf.append(line)
        elif line.startswith("## "):
            if buf:
                sections.append((current_title, buf))
                buf = []
            current_title = f"{doc_title} / {line[3:].strip()}"
            buf.append(line)
        else:
            buf.append(line)
    if buf:
        sections.append((current_title, buf))

    chunks: list[KnowledgeChunk] = []
    for idx, (sec_title, sec_lines) in enumerate(sections, start=1):
        content = "\n".join(sec_lines).strip()
        if not content:
            continue
        chunk_id = f"{brand_code}:{source_type}:{doc_slug}#s{idx}"
        chunks.append(
            KnowledgeChunk(
                chunk_id=chunk_id,
                brand_code=brand_code,
                source_type=source_type,
                doc_slug=doc_slug,
                title=sec_title,
                content=content,
                exact_ids=tuple(extract_exact_ids(content)),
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
