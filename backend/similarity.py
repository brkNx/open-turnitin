"""3-tier Turnitin-style similarity engine: Local Repo + Academic APIs + Web Search + Overlap De-duplication."""

from __future__ import annotations

import asyncio
import difflib
import html
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from backend.parser import is_excluded, split_sentences, tokenize_with_offsets
from backend.storage import DB_PATH, query_candidate_docs, winnow_fingerprints

SOURCE_COLORS = [
    "#e11d48",  # rose
    "#2563eb",  # blue
    "#7c3aed",  # violet
    "#d97706",  # amber
    "#059669",  # emerald
    "#0891b2",  # cyan
    "#db2777",  # pink
    "#4f46e5",  # indigo
    "#ea580c",  # orange
    "#0d9488",  # teal
]

_STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "for", "are", "was", "were",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who",
    "will", "can", "into", "more", "than", "also", "been", "such", "their",
    "they", "these", "those", "there", "about", "between", "through", "during",
    "bir", "ve", "ile", "için", "olan", "olarak", "gibi", "daha", "çok", "ama",
    "ancak", "fakat", "bu", "şu", "o", "da", "de", "mi", "mu", "mı", "mü",
}

_TR_HINT_RE = re.compile(r"[çğıöşüÇĞİÖŞÜ]")
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _detect_wiki_lang(text: str) -> str:
    if _TR_HINT_RE.search(text):
        return "tr"
    return "en"


def _sample_query_phrases(
    sentences: list[dict[str, Any]],
    exclusions: list[tuple[int, int]],
    max_queries: int = 8,
    phrase_len: int = 8,
) -> list[str]:
    """Pick representative multi-word phrases spread evenly across non-excluded sentences."""
    candidates: list[str] = []
    for sent in sentences:
        if is_excluded(sent["start"], sent["end"], exclusions):
            continue
        words = [w for w, _, _ in tokenize_with_offsets(sent["text"])]
        if len(words) < 6:
            continue
        content_words = [w for w in words if w not in _STOPWORDS and len(w) > 2]
        if len(content_words) < 4:
            continue
        slice_words = words[: min(len(words), phrase_len)]
        candidates.append(" ".join(slice_words))

    if not candidates:
        return []
    if len(candidates) <= max_queries:
        return candidates

    step = len(candidates) / max_queries
    picked = [candidates[int(i * step)] for i in range(max_queries)]
    return list(dict.fromkeys(picked))


def _reconstruct_openalex_abstract(inv_idx: dict[str, list[int]] | None) -> str:
    if not inv_idx:
        return ""
    pos_map: dict[int, str] = {}
    for word, positions in inv_idx.items():
        for pos in positions:
            pos_map[pos] = word
    if not pos_map:
        return ""
    max_pos = max(pos_map.keys())
    return " ".join(pos_map.get(i, "") for i in range(max_pos + 1)).strip()


async def _fetch_openalex(
    client: httpx.AsyncClient,
    phrases: list[str],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    oa_urls: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    async def _query_one(q: str) -> None:
        try:
            async with sem:
                r = await client.get(
                    "https://api.openalex.org/works",
                    params={
                        "search": q,
                        "per-page": 3,
                        "select": "id,title,doi,abstract_inverted_index,primary_location,open_access",
                    },
                )
            if r.status_code != 200:
                return
            for work in r.json().get("results", []):
                wid = work.get("id") or work.get("title")
                if not wid or wid in seen_ids:
                    continue
                abstract = _reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
                title = (work.get("title") or "Academic Work").strip()
                combined = f"{title}. {abstract}".strip()
                if len(combined.split()) < 8:
                    continue
                seen_ids.add(wid)
                oa_info = work.get("open_access") or {}
                oa_url = oa_info.get("oa_url") or ""
                url = work.get("doi") or (work.get("primary_location") or {}).get("landing_page_url") or oa_url or wid
                entry = {
                    "source_id": f"pub_oa_{len(sources)}",
                    "title": title,
                    "url": url,
                    "category": "publications",
                    "text": combined,
                }
                sources.append(entry)
                if oa_url.startswith("http") and not oa_url.lower().endswith(".pdf"):
                    oa_urls.append({"entry": entry, "oa_url": oa_url})
        except Exception:
            return

    await asyncio.gather(*[_query_one(q) for q in phrases[:12]])

    async def _enrich_oa(item: dict[str, Any]) -> None:
        try:
            async with sem:
                r = await client.get(item["oa_url"], timeout=4.0)
            if r.status_code != 200:
                return
            ctype = (r.headers.get("content-type") or "").lower()
            if "html" not in ctype and "text" not in ctype:
                return
            raw_html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", r.text[:150000])
            stripped = html.unescape(_HTML_TAG_RE.sub(" ", raw_html))
            stripped = re.sub(r"\s+", " ", stripped).strip()[:25000]
            if len(stripped.split()) > len(item["entry"]["text"].split()):
                item["entry"]["text"] = f"{item['entry']['title']}. {stripped}"
        except Exception:
            return

    if oa_urls:
        await asyncio.gather(*[_enrich_oa(item) for item in oa_urls[:4]])
    return sources


async def _fetch_crossref(
    client: httpx.AsyncClient,
    phrases: list[str],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen: set[str] = set()

    async def _query_one(q: str) -> None:
        try:
            async with sem:
                r = await client.get(
                    "https://api.crossref.org/works",
                    params={"query.bibliographic": q, "rows": 3, "select": "DOI,title,abstract,URL"},
                )
            if r.status_code != 200:
                return
            for item in r.json().get("message", {}).get("items", []):
                doi = item.get("DOI") or ""
                titles = item.get("title") or []
                title = (titles[0] if titles else "").strip()
                if not title or (doi or title) in seen:
                    continue
                raw_abs = _HTML_TAG_RE.sub(" ", item.get("abstract") or "")
                raw_abs = html.unescape(raw_abs).strip()
                combined = f"{title}. {raw_abs}".strip()
                if len(combined.split()) < 8:
                    continue
                seen.add(doi or title)
                sources.append(
                    {
                        "source_id": f"pub_cr_{len(sources)}",
                        "title": title,
                        "url": item.get("URL") or (f"https://doi.org/{doi}" if doi else ""),
                        "category": "publications",
                        "text": combined,
                    }
                )
        except Exception:
            return

    await asyncio.gather(*[_query_one(q) for q in phrases[:8]])
    return sources


async def _fetch_wikipedia(
    client: httpx.AsyncClient,
    phrases: list[str],
    lang: str,
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen_titles: set[str] = set()
    langs = [lang] if lang == "en" else [lang, "en"]

    async def _search_lang(wlang: str, q: str) -> None:
        api = f"https://{wlang}.wikipedia.org/w/api.php"
        try:
            async with sem:
                sr = await client.get(
                    api,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": q,
                        "srlimit": 2,
                        "format": "json",
                    },
                )
            if sr.status_code != 200:
                return
            hits = sr.json().get("query", {}).get("search", [])
            titles = [h["title"] for h in hits if h.get("title") and h["title"] not in seen_titles]
            if not titles:
                return
            seen_titles.update(titles)
            async with sem:
                ex = await client.get(
                    api,
                    params={
                        "action": "query",
                        "prop": "extracts",
                        "explaintext": 1,
                        "exintro": 0,
                        "exchars": 6000,
                        "titles": "|".join(titles[:2]),
                        "format": "json",
                    },
                )
            if ex.status_code != 200:
                return
            pages = ex.json().get("query", {}).get("pages", {})
            for page in pages.values():
                title = page.get("title")
                extract = (page.get("extract") or "").strip()
                if not title or len(extract.split()) < 15:
                    continue
                sources.append(
                    {
                        "source_id": f"pub_wiki_{wlang}_{len(sources)}",
                        "title": f"Wikipedia: {title}",
                        "url": f"https://{wlang}.wikipedia.org/wiki/{title.replace(' ', '_')}",
                        "category": "publications",
                        "text": extract,
                    }
                )
        except Exception:
            return

    tasks = [_search_lang(wlang, q) for wlang in langs for q in phrases[:8]]
    await asyncio.gather(*tasks)
    return sources


async def _fetch_semanticscholar(
    client: httpx.AsyncClient,
    phrases: list[str],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    async def _query_one(q: str) -> None:
        try:
            async with sem:
                r = await client.get(
                    "https://api.semanticscholar.org/graph/v1/paper/search",
                    params={"query": q, "limit": 3, "fields": "paperId,title,abstract,url"},
                )
            if r.status_code != 200:
                return
            for paper in r.json().get("data", []):
                pid = paper.get("paperId") or paper.get("title")
                if not pid or pid in seen_ids:
                    continue
                title = (paper.get("title") or "").strip()
                abstract = (paper.get("abstract") or "").strip()
                combined = f"{title}. {abstract}".strip()
                if len(combined.split()) < 8:
                    continue
                seen_ids.add(pid)
                sources.append(
                    {
                        "source_id": f"pub_s2_{len(sources)}",
                        "title": title or "Semantic Scholar Paper",
                        "url": paper.get("url") or f"https://www.semanticscholar.org/paper/{pid}",
                        "category": "publications",
                        "text": combined,
                    }
                )
        except Exception:
            return

    await asyncio.gather(*[_query_one(q) for q in phrases[:8]])
    return sources


async def _fetch_arxiv(
    client: httpx.AsyncClient,
    phrases: list[str],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    ns = "{http://www.w3.org/2005/Atom}"

    async def _query_one(q: str) -> None:
        try:
            terms = " ".join(q.split()[:6])
            async with sem:
                r = await client.get(
                    "https://export.arxiv.org/api/query",
                    params={"search_query": f"all:{terms}", "start": 0, "max_results": 3},
                )
            if r.status_code != 200:
                return
            root = ET.fromstring(r.text)
            for entry in root.findall(f"{ns}entry"):
                aid = (entry.findtext(f"{ns}id") or "").strip()
                title = re.sub(r"\s+", " ", (entry.findtext(f"{ns}title") or "")).strip()
                summary = re.sub(r"\s+", " ", (entry.findtext(f"{ns}summary") or "")).strip()
                if not aid or aid in seen_ids or len(summary.split()) < 10:
                    continue
                seen_ids.add(aid)
                sources.append(
                    {
                        "source_id": f"pub_arxiv_{len(sources)}",
                        "title": title or "arXiv Preprint",
                        "url": aid,
                        "category": "publications",
                        "text": f"{title}. {summary}",
                    }
                )
        except Exception:
            return

    await asyncio.gather(*[_query_one(q) for q in phrases[:6]])
    return sources


def _decode_ddg_url(href: str) -> str:
    if "uddg=" in href:
        parsed = urlparse(href)
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    if href.startswith("//"):
        return "https:" + href
    return href


async def _fetch_web_ddg(
    client: httpx.AsyncClient,
    phrases: list[str],
    sem: asyncio.Semaphore,
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []
    seen_urls: set[str] = set()
    link_re = re.compile(
        r'<a[^>]+class="[^"]*result__a[^"]*"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
        re.IGNORECASE | re.DOTALL,
    )
    snip_re = re.compile(
        r'<a[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</a>|<div[^>]+class="[^"]*result__snippet[^"]*"[^>]*>(.*?)</div>',
        re.IGNORECASE | re.DOTALL,
    )

    async def _query_one(q: str) -> None:
        try:
            async with sem:
                r = await client.post(
                    "https://html.duckduckgo.com/html/",
                    data={"q": f'"{q}"'},
                    headers={"Content-Type": "application/x-www-form-urlencoded"},
                )
            if r.status_code != 200:
                return
            body = r.text
            links = link_re.findall(body)
            snips = snip_re.findall(body)
            for idx, (href, raw_title) in enumerate(links[:3]):
                url = _decode_ddg_url(html.unescape(href))
                if not url.startswith("http") or url in seen_urls:
                    continue
                seen_urls.add(url)
                title = html.unescape(_HTML_TAG_RE.sub("", raw_title)).strip() or url
                snip_tuple = snips[idx] if idx < len(snips) else ("", "")
                snip_raw = snip_tuple[0] or snip_tuple[1]
                snippet = html.unescape(_HTML_TAG_RE.sub("", snip_raw)).strip()
                combined = f"{title}. {snippet}".strip()
                if len(combined.split()) < 6:
                    continue
                sources.append(
                    {
                        "source_id": f"web_ddg_{len(sources)}",
                        "title": title,
                        "url": url,
                        "category": "internet",
                        "text": combined,
                    }
                )
        except Exception:
            return

    await asyncio.gather(*[_query_one(q) for q in phrases[:10]])

    # Fetch full prose for top web hits (up to 10 unique URLs) instead of relying solely on snippets
    async def _enrich_page(src: dict[str, Any]) -> None:
        try:
            async with sem:
                r = await client.get(src["url"], timeout=4.0)
            if r.status_code != 200:
                return
            ctype = (r.headers.get("content-type") or "").lower()
            if "html" not in ctype and "text" not in ctype:
                return
            raw_html = r.text[:150000]
            raw_html = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", raw_html)
            stripped = html.unescape(_HTML_TAG_RE.sub(" ", raw_html))
            stripped = re.sub(r"\s+", " ", stripped).strip()[:25000]
            if len(stripped.split()) > len(src["text"].split()):
                src["text"] = f"{src['title']}. {stripped}"
        except Exception:
            return

    if sources:
        await asyncio.gather(*[_enrich_page(s) for s in sources[:10]])
    return sources


def _align_candidate_spans(
    doc_words: list[str],
    doc_tokens: list[tuple[str, int, int]],
    doc_sentences: list[dict[str, Any]],
    exclusions: list[tuple[int, int]],
    source: dict[str, Any],
    min_match_words: int,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Find exact k-gram runs (merged across <=3-word gaps) + paraphrased sentence matches."""
    src_tokens = tokenize_with_offsets(source["text"])
    src_words = [w for w, _, _ in src_tokens]
    if len(src_words) < k or len(doc_words) < k:
        return []

    src_kgrams: dict[tuple[str, ...], list[int]] = {}
    for j in range(len(src_words) - k + 1):
        gram = tuple(src_words[j : j + k])
        src_kgrams.setdefault(gram, []).append(j)

    # Find matching token intervals [start_tok, end_tok) in doc_words
    raw_runs: list[tuple[int, int]] = []
    i = 0
    while i <= len(doc_words) - k:
        gram = tuple(doc_words[i : i + k])
        positions = src_kgrams.get(gram)
        if not positions:
            i += 1
            continue
        best_len = k
        for j in positions:
            run_len = k
            while (
                i + run_len < len(doc_words)
                and j + run_len < len(src_words)
                and doc_words[i + run_len] == src_words[j + run_len]
            ):
                run_len += 1
            if run_len > best_len:
                best_len = run_len
        raw_runs.append((i, i + best_len))
        i += best_len

    # Merge adjacent runs separated by <= 3 tokens (catches minor edits / synonym swaps)
    merged_runs: list[tuple[int, int]] = []
    for s_tok, e_tok in raw_runs:
        if merged_runs and s_tok - merged_runs[-1][1] <= 3:
            merged_runs[-1] = (merged_runs[-1][0], max(merged_runs[-1][1], e_tok))
        else:
            merged_runs.append((s_tok, e_tok))

    spans: list[dict[str, Any]] = []
    covered_toks: set[int] = set()
    for s_tok, e_tok in merged_runs:
        word_len = e_tok - s_tok
        if word_len < min_match_words:
            continue
        start_char = doc_tokens[s_tok][1]
        end_char = doc_tokens[e_tok - 1][2]
        if is_excluded(start_char, end_char, exclusions):
            continue
        covered_toks.update(range(s_tok, e_tok))
        spans.append(
            {
                "source_id": source["source_id"],
                "start_tok": s_tok,
                "end_tok": e_tok,
                "start_char": start_char,
                "end_char": end_char,
                "word_count": word_len,
                "match_type": "exact",
            }
        )

    # Paraphrase / fuzzy sentence alignment for non-matched sentences
    src_sentences = split_sentences(source["text"])
    if src_sentences:
        src_sent_words = [
            set(w for w, _, _ in tokenize_with_offsets(ss["text"]))
            for ss in src_sentences
        ]
        for sent in doc_sentences:
            if sent["word_count"] < max(6, min_match_words):
                continue
            if is_excluded(sent["start"], sent["end"], exclusions):
                continue
            sent_tok_indices = [
                idx
                for idx, (_, ts, te) in enumerate(doc_tokens)
                if ts >= sent["start"] and te <= sent["end"]
            ]
            if not sent_tok_indices:
                continue
            if sum(1 for idx in sent_tok_indices if idx in covered_toks) >= len(sent_tok_indices) * 0.5:
                continue

            doc_set = {doc_words[idx] for idx in sent_tok_indices}
            best_ratio = 0.0
            for idx, sset in enumerate(src_sent_words):
                if not sset:
                    continue
                overlap = len(doc_set & sset) / max(len(doc_set), 1)
                if overlap < 0.42:
                    continue
                ratio = difflib.SequenceMatcher(
                    None,
                    sent["text"].lower(),
                    src_sentences[idx]["text"].lower(),
                ).ratio()
                if ratio > best_ratio:
                    best_ratio = ratio

            if best_ratio >= 0.58:
                s_tok = sent_tok_indices[0]
                e_tok = sent_tok_indices[-1] + 1
                spans.append(
                    {
                        "source_id": source["source_id"],
                        "start_tok": s_tok,
                        "end_tok": e_tok,
                        "start_char": sent["start"],
                        "end_char": sent["end"],
                        "word_count": len(sent_tok_indices),
                        "match_type": "paraphrase",
                    }
                )

    return spans


async def analyze_similarity(
    text: str,
    exclude_quotes: bool = False,
    exclude_bibliography: bool = False,
    exclude_small_matches: bool = True,
    min_match_words: int = 8,
    check_web: bool = True,
    check_academic: bool = True,
    check_local_repo: bool = True,
    exclusions: list[tuple[int, int]] | None = None,
    db_path: Path = DB_PATH,
) -> dict[str, Any]:
    """Run Turnitin-style 3-tier similarity search and overlap de-duplication."""
    doc_tokens = tokenize_with_offsets(text)
    doc_words = [w for w, _, _ in doc_tokens]
    doc_sentences = split_sentences(text)
    if exclusions is None:
        exclusions = []

    effective_min = max(4, min_match_words if exclude_small_matches else 4)
    eligible_tokens = [
        idx
        for idx, (_, ts, te) in enumerate(doc_tokens)
        if not is_excluded(ts, te, exclusions)
    ]
    total_eligible = max(len(eligible_tokens), 1)

    candidate_sources: list[dict[str, Any]] = []

    # Tier 1: Local repository via Winnowing
    if check_local_repo and len(doc_words) >= 5:
        fps = winnow_fingerprints(doc_words)
        hashes = [h for h, _ in fps]
        for doc in query_candidate_docs(hashes, limit=15, db_path=db_path):
            candidate_sources.append(
                {
                    "source_id": f"repo_{doc['id']}",
                    "title": doc["title"],
                    "url": "",
                    "category": "repository",
                    "text": doc["text"],
                }
            )

    # Tier 2 & 3: Academic & Web APIs concurrently (scale query count for long documents)
    dynamic_max_queries = min(24, max(8, len(doc_words) // 450))
    phrases = _sample_query_phrases(
        doc_sentences,
        exclusions,
        max_queries=dynamic_max_queries,
        phrase_len=8,
    )
    if phrases and (check_academic or check_web):
        headers = {
            "User-Agent": "OpenTurnitin/1.0 (+https://github.com/brkNx/open-turnitin)",
        }
        sem = asyncio.Semaphore(8)
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True, headers=headers) as client:
            tasks = []
            if check_academic:
                wiki_lang = _detect_wiki_lang(text)
                tasks.append(_fetch_openalex(client, phrases, sem))
                tasks.append(_fetch_wikipedia(client, phrases, wiki_lang, sem))
                tasks.append(_fetch_crossref(client, phrases, sem))
                tasks.append(_fetch_semanticscholar(client, phrases, sem))
                tasks.append(_fetch_arxiv(client, phrases, sem))
            if check_web:
                tasks.append(_fetch_web_ddg(client, phrases, sem))
            batches = await asyncio.gather(*tasks, return_exceptions=True)
            for batch in batches:
                if isinstance(batch, list):
                    candidate_sources.extend(batch)

    # Align spans for every candidate source
    source_map = {s["source_id"]: s for s in candidate_sources}
    all_spans: list[dict[str, Any]] = []
    for src in candidate_sources:
        spans = _align_candidate_spans(
            doc_words=doc_words,
            doc_tokens=doc_tokens,
            doc_sentences=doc_sentences,
            exclusions=exclusions,
            source=src,
            min_match_words=effective_min,
        )
        all_spans.extend(spans)

    # Overlap de-duplication (Turnitin primary-source greedy assignment)
    # Prefer longer spans and exact matches over paraphrases
    all_spans.sort(
        key=lambda sp: (
            sp["word_count"],
            1 if sp["match_type"] == "exact" else 0,
        ),
        reverse=True,
    )

    token_owner: dict[int, str] = {}
    token_type: dict[int, str] = {}
    for sp in all_spans:
        unclaimed = [
            idx
            for idx in range(sp["start_tok"], sp["end_tok"])
            if idx not in token_owner and not is_excluded(doc_tokens[idx][1], doc_tokens[idx][2], exclusions)
        ]
        if len(unclaimed) < effective_min:
            continue
        for idx in unclaimed:
            token_owner[idx] = sp["source_id"]
            token_type[idx] = sp["match_type"]

    # Tally per-source matched tokens
    source_tok_counts: dict[str, int] = {}
    for sid in token_owner.values():
        source_tok_counts[sid] = source_tok_counts.get(sid, 0) + 1

    ranked_sids = sorted(
        source_tok_counts.keys(),
        key=lambda sid: source_tok_counts[sid],
        reverse=True,
    )

    sid_to_index: dict[str, int] = {}
    sid_to_color: dict[str, str] = {}
    ranked_sources: list[dict[str, Any]] = []
    for idx, sid in enumerate(ranked_sids, start=1):
        src = source_map[sid]
        color = SOURCE_COLORS[(idx - 1) % len(SOURCE_COLORS)]
        sid_to_index[sid] = idx
        sid_to_color[sid] = color
        matched_words = source_tok_counts[sid]
        pct = round((matched_words / total_eligible) * 100.0, 1)
        ranked_sources.append(
            {
                "id": sid,
                "index": idx,
                "title": src["title"],
                "url": src["url"],
                "category": src["category"],
                "color": color,
                "matched_words": matched_words,
                "match_pct": pct,
                "snippet": src["text"][:240].strip(),
            }
        )

    # Build contiguous non-overlapping character highlight spans from token_owner
    highlights: list[dict[str, Any]] = []
    if token_owner:
        sorted_toks = sorted(token_owner.keys())
        cur_sid = token_owner[sorted_toks[0]]
        cur_type = token_type[sorted_toks[0]]
        run_start_tok = sorted_toks[0]
        prev_tok = sorted_toks[0]

        for tok_idx in sorted_toks[1:]:
            sid = token_owner[tok_idx]
            mtype = token_type[tok_idx]
            if sid == cur_sid and tok_idx - prev_tok <= 2:
                prev_tok = tok_idx
                if mtype == "exact":
                    cur_type = "exact"
            else:
                highlights.append(
                    {
                        "start": doc_tokens[run_start_tok][1],
                        "end": doc_tokens[prev_tok][2],
                        "source_id": cur_sid,
                        "source_index": sid_to_index[cur_sid],
                        "color": sid_to_color[cur_sid],
                        "match_type": cur_type,
                    }
                )
                cur_sid = sid
                cur_type = mtype
                run_start_tok = tok_idx
                prev_tok = tok_idx

        highlights.append(
            {
                "start": doc_tokens[run_start_tok][1],
                "end": doc_tokens[prev_tok][2],
                "source_id": cur_sid,
                "source_index": sid_to_index[cur_sid],
                "color": sid_to_color[cur_sid],
                "match_type": cur_type,
            }
        )

    # Category breakdown
    cat_counts = {"internet": 0, "publications": 0, "repository": 0}
    for sid in token_owner.values():
        cat = source_map[sid]["category"]
        if cat in cat_counts:
            cat_counts[cat] += 1

    overall_score = round((len(token_owner) / total_eligible) * 100.0, 1)
    breakdown = {
        "internet_pct": round((cat_counts["internet"] / total_eligible) * 100.0, 1),
        "publications_pct": round((cat_counts["publications"] / total_eligible) * 100.0, 1),
        "repository_pct": round((cat_counts["repository"] / total_eligible) * 100.0, 1),
    }

    return {
        "overall_score": min(100.0, overall_score),
        "matched_words": len(token_owner),
        "eligible_words": len(eligible_tokens),
        "queries_run": len(phrases),
        "candidates_checked": len(candidate_sources),
        "breakdown": breakdown,
        "sources": ranked_sources,
        "highlights": highlights,
    }
