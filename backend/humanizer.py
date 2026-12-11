"""Academic text humanizer: offline stylistic/structural rewriter + optional OpenAI-compatible LLM."""

from __future__ import annotations

import asyncio
import hashlib
import re
from typing import Any

import httpx

from backend.ai_detector import analyze_ai_writing

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u2060]")

# High-frequency LLM cliché phrases -> varied academic replacements (case-preserving)
_PHRASE_MAP: list[tuple[re.Pattern[str], list[str]]] = [
    (re.compile(r"\bMoreover,\s+"), ["Beyond that, ", "In the same vein, ", "Added to this, ", "Also, "]),
    (re.compile(r"\bFurthermore,\s+"), ["In addition, ", "What is more, ", "Alongside this, ", "Equally, "]),
    (re.compile(r"\bAdditionally,\s+"), ["Also, ", "On top of that, ", "Further, "]),
    (re.compile(r"\bConsequently,\s+"), ["As a result, ", "Because of this, ", "In turn, ", "Thus, "]),
    (re.compile(r"\bIn conclusion,\s+"), ["To sum up, ", "Taken together, ", "Overall, "]),
    (re.compile(r"\bIt is important to note that\s+", re.IGNORECASE), ["Notably, ", "One should note that ", "Importantly, "]),
    (re.compile(r"\bIt is worth noting that\s+", re.IGNORECASE), ["Worth noting is that ", "Notably, "]),
    (re.compile(r"\bplays a crucial role in\b", re.IGNORECASE), ["is central to", "heavily shapes", "matters greatly for"]),
    (re.compile(r"\bplays a pivotal role in\b", re.IGNORECASE), ["anchors", "directly shapes", "drives"]),
    (re.compile(r"\bin today's rapidly evolving\b", re.IGNORECASE), ["in the current", "across today's changing"]),
    (re.compile(r"\bdelve into\b", re.IGNORECASE), ["examine", "look closely at", "unpack"]),
    (re.compile(r"\bunderscores the importance of\b", re.IGNORECASE), ["highlights why", "points to the value of"]),
    (re.compile(r"\bcomprehensive\b", re.IGNORECASE), ["thorough", "detailed", "broad"]),
    (re.compile(r"\bpivotal\b", re.IGNORECASE), ["key", "central", "decisive"]),
    (re.compile(r"\butilize\b", re.IGNORECASE), ["use", "apply", "draw on"]),
    (re.compile(r"\butilizing\b", re.IGNORECASE), ["using", "applying"]),
    (re.compile(r"\bfacilitate\b", re.IGNORECASE), ["support", "enable", "make easier"]),
    (re.compile(r"\bleverage\b", re.IGNORECASE), ["use", "rely on", "tap into"]),
    (re.compile(r"\benhance\b", re.IGNORECASE), ["improve", "strengthen", "raise"]),
    (re.compile(r"\bnumerous\b", re.IGNORECASE), ["many", "several", "a range of"]),
    (re.compile(r"\bmultifaceted\b", re.IGNORECASE), ["complex", "varied"]),
    # Turkish LLM clichés
    (re.compile(r"\bBununla birlikte,\s+"), ["Öte yandan, ", "Buna karşın, ", "Ayrıca, "]),
    (re.compile(r"\bSonuç olarak,\s+"), ["Özetle, ", "Genel olarak, ", "Buradan hareketle, "]),
    (re.compile(r"\bBu bağlamda,\s+"), ["Bu çerçevede, ", "Burada, ", "Bu açıdan, "]),
    (re.compile(r"\bönemli bir rol oynamaktadır\b", re.IGNORECASE), ["belirleyici bir etkiye sahiptir", "doğrudan katkı sunar"]),
    (re.compile(r"\bbüyük önem taşımaktadır\b", re.IGNORECASE), ["kritik bir yer tutar", "oldukça değerlidir"]),
    (re.compile(r"\bkapsamlı bir şekilde\b", re.IGNORECASE), ["ayrıntılı biçimde", "derinlemesine"]),
    (re.compile(r"\bgünümüzde hızla gelişen\b", re.IGNORECASE), ["bugün hızla değişen", "çağdaş"]),
]

_SPLIT_JUNCTIONS = [
    re.compile(r";\s+"),
    re.compile(r",\s+(?:which|whereas|while)\s+"),
]


def _pick_variant(seed_str: str, options: list[str], occurrence_idx: int) -> str:
    digest = hashlib.blake2b(seed_str.encode("utf-8"), digest_size=4).digest()
    base = int.from_bytes(digest, "little")
    return options[(base + occurrence_idx) % len(options)]


def _match_case(template: str, replacement: str) -> str:
    if not template or not replacement:
        return replacement
    if template[0].isupper() and replacement[0].islower():
        return replacement[0].upper() + replacement[1:]
    if template[0].islower() and replacement[0].isupper():
        return replacement[0].lower() + replacement[1:]
    return replacement


def _humanize_offline(text: str, strength: str = "balanced") -> tuple[str, int]:
    """Rewrite LLM-typical patterns and vary sentence rhythm locally without external APIs."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    changes = 0

    max_patterns = len(_PHRASE_MAP) if strength != "light" else 14
    for p_idx, (pattern, options) in enumerate(_PHRASE_MAP[:max_patterns]):
        occ = 0

        def _repl(m: re.Match[str]) -> str:
            nonlocal changes, occ
            orig = m.group(0)
            chosen = _pick_variant(f"{p_idx}:{orig}", options, occ)
            occ += 1
            changes += 1
            return _match_case(orig, chosen)

        cleaned = pattern.sub(_repl, cleaned)

    # Increase burstiness by splitting long uniform sentences at safe junctions
    if strength in {"balanced", "strong"}:
        paragraphs = cleaned.split("\n")
        new_paragraphs: list[str] = []
        for para in paragraphs:
            if not para.strip():
                new_paragraphs.append(para)
                continue
            sents = re.split(r"(?<=[.!?])\s+", para)
            out_sents: list[str] = []
            for s_idx, sent in enumerate(sents):
                words = sent.split()
                if len(words) >= (22 if strength == "balanced" else 17):
                    split_done = False
                    for j_re in _SPLIT_JUNCTIONS:
                        m = j_re.search(sent)
                        if m and 6 <= len(sent[: m.start()].split()) <= len(words) - 5:
                            left = sent[: m.start()].rstrip(" ,;") + "."
                            right_raw = sent[m.end() :].strip()
                            if right_raw:
                                if "; " in m.group(0):
                                    right = right_raw[0].upper() + right_raw[1:]
                                elif "which" in m.group(0):
                                    right = "This " + right_raw
                                else:
                                    right = "Meanwhile, " + right_raw[0].lower() + right_raw[1:]
                                out_sents.append(left)
                                out_sents.append(right)
                                changes += 1
                                split_done = True
                                break
                    if not split_done:
                        out_sents.append(sent)
                else:
                    out_sents.append(sent)
            new_paragraphs.append(" ".join(out_sents))
        cleaned = "\n".join(new_paragraphs)

    # Strong mode: collapse excessive formal passive/transitions slightly
    if strength == "strong":
        strong_swaps = [
            (re.compile(r"\bIn order to\b"), "To"),
            (re.compile(r"\bin order to\b"), "to"),
            (re.compile(r"\bdue to the fact that\b", re.IGNORECASE), "because"),
            (re.compile(r"\bin the event that\b", re.IGNORECASE), "if"),
            (re.compile(r"\ba significant number of\b", re.IGNORECASE), "many"),
        ]
        for pat, rep in strong_swaps:
            cleaned, n = pat.subn(rep, cleaned)
            changes += n

    return cleaned, changes


async def _humanize_with_llm(
    text: str,
    strength: str,
    api_key: str | None,
    base_url: str | None,
    model: str | None,
) -> str:
    endpoint = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
    chosen_model = (model or "").strip() or ("llama3.1" if base_url and "11434" in base_url else "gpt-4o-mini")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    tone_hint = {
        "light": "Make minimal natural edits to remove robotic phrasing.",
        "balanced": "Rewrite naturally with varied sentence lengths and human academic rhythm.",
        "strong": "Thoroughly vary sentence structure, rhythm, and phrasing while keeping 100% of the facts and citations intact.",
    }.get(strength, "Rewrite naturally with varied sentence lengths.")

    system_prompt = (
        "You are an academic editor. Rewrite the user's text in the exact same language so it reads like "
        "authentic human scholarly writing. Vary sentence lengths naturally (mix short and longer sentences), "
        "avoid generic AI clichés and repetitive transitions, and preserve all technical terms, numbers, "
        f"quotes, and citations unchanged. {tone_hint} Output only the rewritten text with no commentary."
    )

    # Split into chunks <= 2500 chars by paragraph
    paragraphs = text.split("\n\n")
    chunks: list[str] = []
    buf = ""
    for p in paragraphs:
        if buf and len(buf) + len(p) + 2 > 2500:
            chunks.append(buf)
            buf = p
        else:
            buf = f"{buf}\n\n{p}".strip() if buf else p
    if buf:
        chunks.append(buf)

    async with httpx.AsyncClient(timeout=45.0) as client:
        rewritten_chunks: list[str] = []
        for chunk in chunks:
            r = await client.post(
                endpoint,
                headers=headers,
                json={
                    "model": chosen_model,
                    "temperature": 0.7,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": chunk},
                    ],
                },
            )
            r.raise_for_status()
            data = r.json()
            content = data["choices"][0]["message"]["content"].strip()
            rewritten_chunks.append(content)
        return "\n\n".join(rewritten_chunks)


async def humanize_text(
    text: str,
    strength: str = "balanced",
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Humanize text (via optional LLM or built-in offline engine) and re-score with AI detector."""
    strength_norm = strength if strength in {"light", "balanced", "strong"} else "balanced"
    before_ai = await asyncio.to_thread(analyze_ai_writing, text)

    mode_used = "local"
    llm_error: str | None = None
    changes_made = 0

    if (api_key and api_key.strip()) or (base_url and base_url.strip()):
        try:
            humanized = await _humanize_with_llm(text, strength_norm, api_key, base_url, model)
            mode_used = "llm"
            changes_made = 1
        except Exception as exc:
            llm_error = str(exc)
            humanized, changes_made = _humanize_offline(text, strength_norm)
    else:
        humanized, changes_made = _humanize_offline(text, strength_norm)

    after_ai = await asyncio.to_thread(analyze_ai_writing, humanized)
    before_score = float(before_ai["overall_score"])
    after_score = float(after_ai["overall_score"])

    return {
        "humanized_text": humanized,
        "before_ai_score": before_score,
        "after_ai_score": after_score,
        "delta": round(after_score - before_score, 1),
        "changes_made": changes_made,
        "mode_used": mode_used,
        "llm_error": llm_error,
        "before_metrics": before_ai["metrics"],
        "after_metrics": after_ai["metrics"],
        "model_status": after_ai["model_status"],
    }
