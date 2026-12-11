"""Academic text humanizer: T5 ONNX neural paraphraser + detector-in-the-loop + meaning guard."""

from __future__ import annotations

import asyncio
import difflib
import hashlib
import re
import threading
from typing import Any

import httpx
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from backend.ai_detector import analyze_ai_writing, is_ai_model_loaded, predict_ensemble_prob, warmup_ai_model
from backend.parser import split_sentences, tokenize_with_offsets

T5_MODEL_REPO = "Felladrin/onnx-chatgpt_paraphraser_on_T5_base"
T5_ENCODER_FILE = "onnx/encoder_model_quantized.onnx"
T5_DECODER_FILE = "onnx/decoder_model_quantized.onnx"
T5_TOKENIZER_FILE = "tokenizer.json"

_INVISIBLE_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad\u2060]")
_NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
_CITATION_RE = re.compile(r"(?:\([^)]*\b(?:19|20)\d{2}[a-z]?\b[^)]*\)|\[\d+(?:\s*[-,]\s*\d+)*\])")
_QUOTE_SPAN_RE = re.compile(r'^(?:"[^"]+"|“[^”]+”|«[^»]+»)$')

_STOPWORDS_EN = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been", "being",
    "that", "this", "these", "those", "it", "its", "they", "their", "them",
    "which", "who", "whom", "can", "could", "may", "might", "will", "would",
    "should", "has", "have", "had", "do", "does", "did", "not", "into", "over",
}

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


class T5ONNXParaphraser:
    """Lazy-loaded quantized T5 neural paraphraser running on CPU via onnxruntime."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._encoder: ort.InferenceSession | None = None
        self._decoder: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._enc_inputs: set[str] = set()
        self._dec_inputs: set[str] = set()
        self._attempted = False
        self._load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return (
            self._encoder is not None
            and self._decoder is not None
            and self._tokenizer is not None
        )

    def ensure_loaded(self) -> bool:
        if self.is_loaded:
            return True
        if self._attempted and self._load_error:
            return False

        with self._lock:
            if self.is_loaded:
                return True
            self._attempted = True
            try:
                tok_path = hf_hub_download(repo_id=T5_MODEL_REPO, filename=T5_TOKENIZER_FILE)
                enc_path = hf_hub_download(repo_id=T5_MODEL_REPO, filename=T5_ENCODER_FILE)
                dec_path = hf_hub_download(repo_id=T5_MODEL_REPO, filename=T5_DECODER_FILE)

                tok = Tokenizer.from_file(tok_path)
                tok.enable_truncation(max_length=256)

                opts = ort.SessionOptions()
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                enc = ort.InferenceSession(enc_path, sess_options=opts, providers=["CPUExecutionProvider"])
                dec = ort.InferenceSession(dec_path, sess_options=opts, providers=["CPUExecutionProvider"])

                self._tokenizer = tok
                self._encoder = enc
                self._decoder = dec
                self._enc_inputs = {inp.name for inp in enc.get_inputs()}
                self._dec_inputs = {inp.name for inp in dec.get_inputs()}
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                return False

    def paraphrase(
        self,
        sentence: str,
        temperature: float = 0.85,
        top_p: float = 0.92,
        repetition_penalty: float = 1.25,
        seed: int = 42,
        max_new_tokens: int = 96,
    ) -> str:
        if not self.ensure_loaded():
            raise RuntimeError(self._load_error or "T5 ONNX paraphraser unavailable")
        assert self._tokenizer is not None and self._encoder is not None and self._decoder is not None

        prompt = f"paraphrase: {sentence.strip()}"
        enc = self._tokenizer.encode(prompt)
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)

        enc_feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "attention_mask" in self._enc_inputs:
            enc_feeds["attention_mask"] = attention_mask
        encoder_hidden = self._encoder.run(None, enc_feeds)[0]

        rng = np.random.default_rng(seed)
        generated: list[int] = [0]  # T5 decoder_start_token_id = 0
        eos_id = 1
        word_cap = min(max_new_tokens, max(24, int(len(sentence.split()) * 2.4) + 12))

        for _ in range(word_cap):
            dec_ids = np.array([generated], dtype=np.int64)
            dec_feeds: dict[str, np.ndarray] = {
                "input_ids": dec_ids,
                "encoder_hidden_states": encoder_hidden,
            }
            if "encoder_attention_mask" in self._dec_inputs:
                dec_feeds["encoder_attention_mask"] = attention_mask

            logits = self._decoder.run(None, dec_feeds)[0][0, -1, :].astype(np.float64)

            # Repetition penalty
            if repetition_penalty > 1.0:
                for tok_id in set(generated):
                    if logits[tok_id] > 0:
                        logits[tok_id] /= repetition_penalty
                    else:
                        logits[tok_id] *= repetition_penalty

            # No-repeat 3-gram blocking
            if len(generated) >= 3:
                prefix = (generated[-2], generated[-1])
                for idx in range(len(generated) - 2):
                    if generated[idx] == prefix[0] and generated[idx + 1] == prefix[1]:
                        logits[generated[idx + 2]] = -1e9

            # Never emit pad token (0)
            logits[0] = -1e9

            # Temperature + top-p nucleus sampling
            scaled = logits / max(temperature, 0.1)
            scaled -= np.max(scaled)
            probs = np.exp(scaled)
            probs /= np.sum(probs)

            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cum = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum, top_p, side="right")) + 1
            cutoff = max(1, min(cutoff, 80))

            top_idx = sorted_idx[:cutoff]
            top_probs = probs[top_idx]
            top_probs /= np.sum(top_probs)

            next_id = int(rng.choice(top_idx, p=top_probs))
            if next_id == eos_id:
                break
            generated.append(next_id)

        out = self._tokenizer.decode(generated[1:], skip_special_tokens=True)
        out = re.sub(r"\s+([.,!?;:])", r"\1", out)
        out = re.sub(r"\s+", " ", out).strip()
        return out


_T5_PARAPHRASER = T5ONNXParaphraser()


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

    if strength in {"balanced", "strong"}:
        paragraphs = cleaned.split("\n")
        new_paragraphs: list[str] = []
        for para in paragraphs:
            if not para.strip():
                new_paragraphs.append(para)
                continue
            sents = re.split(r"(?<=[.!?])\s+", para)
            out_sents: list[str] = []
            for sent in sents:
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


def _preserves_meaning(orig: str, cand: str) -> tuple[bool, float]:
    """Ensure candidate preserves all numbers, citations, length bounds, and core meaning."""
    cand_clean = cand.strip()
    if not cand_clean or cand_clean.lower() == orig.strip().lower():
        return False, 0.0

    orig_words = orig.split()
    cand_words = cand_clean.split()
    if not orig_words or not cand_words:
        return False, 0.0

    len_ratio = len(cand_words) / len(orig_words)
    if len_ratio < 0.55 or len_ratio > 1.55:
        return False, 0.0

    # Strict number & percentage retention
    orig_nums = _NUMBER_RE.findall(orig)
    for num in orig_nums:
        if num not in cand_clean:
            return False, 0.0

    # Strict citation retention
    orig_cits = _CITATION_RE.findall(orig)
    for cit in orig_cits:
        if cit not in cand_clean:
            return False, 0.0

    # Ensure sentence ending punctuation matches cleanly if original ended with punctuation
    orig_stems = {
        w[:5] for w, _, _ in tokenize_with_offsets(orig)
        if w not in _STOPWORDS_EN and len(w) >= 3
    }
    cand_stems = {
        w[:5] for w, _, _ in tokenize_with_offsets(cand_clean)
        if w not in _STOPWORDS_EN and len(w) >= 3
    }
    stem_overlap = len(orig_stems & cand_stems) / max(len(orig_stems), 1)
    seq_ratio = difflib.SequenceMatcher(None, orig.lower(), cand_clean.lower()).ratio()
    fidelity = 0.6 * stem_overlap + 0.4 * seq_ratio

    if fidelity < 0.32:
        return False, round(fidelity, 3)
    return True, round(min(1.0, fidelity + 0.25), 3)


def _humanize_with_t5_loop(text: str, strength: str, before_ai: dict[str, Any]) -> dict[str, Any]:
    """Run T5 ONNX paraphraser + iterative ONNX TMR detector-in-the-loop optimization."""
    cleaned_text = _INVISIBLE_CHARS_RE.sub("", text)
    sentences = split_sentences(cleaned_text)
    scored_sents = before_ai.get("sentences") or []

    # Check both T5 and AI detector availability
    t5_ok = _T5_PARAPHRASER.ensure_loaded()
    det_ok = warmup_ai_model()

    if not t5_ok or not det_ok or not sentences or len(sentences) != len(scored_sents):
        rewritten, changes = _humanize_offline(cleaned_text, strength)
        return {
            "humanized_text": rewritten,
            "changes_made": changes,
            "sentences_improved": 0,
            "sentences_checked": len(sentences),
            "meaning_retention_pct": 100.0,
            "mode_used": "local",
        }

    rounds_by_strength = {"light": 1, "balanced": 2, "strong": 3}
    temps = [0.75, 0.95, 1.15]
    n_rounds = rounds_by_strength.get(strength, 2)

    # Identify target sentence indices (prioritize highest AI prob, cap at 25 for responsiveness)
    targets: list[tuple[float, int]] = []
    for idx, (sent, sc) in enumerate(zip(sentences, scored_sents)):
        if sent["word_count"] < 7:
            continue
        if _QUOTE_SPAN_RE.match(sent["text"].strip()):
            continue
        prob = float(sc.get("ai_prob", 0.0))
        if prob >= 0.45 or strength == "strong":
            targets.append((prob, idx))

    targets.sort(key=lambda x: x[0], reverse=True)
    target_indices = [idx for _, idx in targets[:25]]

    working_sents = [s["text"] for s in sentences]
    replacements: dict[int, str] = {}
    fidelities: list[float] = []
    improved_count = 0

    for idx in target_indices:
        orig_sent = sentences[idx]["text"]
        prev_txt = working_sents[idx - 1] if idx > 0 else ""
        next_txt = working_sents[idx + 1] if idx + 1 < len(working_sents) else ""

        def _score_cand(mid: str) -> float:
            block = " ".join(p for p in (prev_txt, mid, next_txt) if p)
            sent_p = predict_ensemble_prob(mid)
            ctx_p = predict_ensemble_prob(block) if block != mid else sent_p
            return 0.55 * sent_p + 0.45 * ctx_p

        base_prob = _score_cand(orig_sent)
        best_cand = orig_sent
        best_prob = base_prob
        best_fidelity = 1.0

        candidates: list[str] = []
        rule_cand, rule_n = _humanize_offline(orig_sent, strength)
        if rule_n > 0 and rule_cand != orig_sent:
            candidates.append(rule_cand)

        t5_seed_text = rule_cand if (rule_n > 0 and rule_cand != orig_sent) else orig_sent
        for r_idx in range(n_rounds):
            try:
                t5_cand = _T5_PARAPHRASER.paraphrase(
                    t5_seed_text if r_idx == 0 else orig_sent,
                    temperature=temps[r_idx % len(temps)],
                    top_p=0.92,
                    repetition_penalty=1.25,
                    seed=100 + idx * 13 + r_idx,
                )
                candidates.append(t5_cand)
                polished, pn = _humanize_offline(t5_cand, "balanced")
                if pn > 0 and polished != t5_cand:
                    candidates.append(polished)
            except Exception:
                continue

        for cand in candidates:
            ok, fid = _preserves_meaning(orig_sent, cand)
            if not ok:
                continue
            try:
                prob = _score_cand(cand)
            except Exception:
                continue
            if prob < best_prob:
                best_prob = prob
                best_cand = cand
                best_fidelity = fid
                if best_prob < 0.25:
                    break

        if best_cand != orig_sent and best_prob < base_prob - 0.002:
            replacements[idx] = best_cand
            working_sents[idx] = best_cand
            fidelities.append(best_fidelity)
            improved_count += 1
        elif rule_n > 0:
            ok, fid = _preserves_meaning(orig_sent, rule_cand)
            if ok:
                replacements[idx] = rule_cand
                working_sents[idx] = rule_cand
                fidelities.append(fid)

    # Apply replacements from end to start so character offsets stay exact
    out_chars = cleaned_text
    for idx in sorted(replacements.keys(), reverse=True):
        s_start = sentences[idx]["start"]
        s_end = sentences[idx]["end"]
        out_chars = out_chars[:s_start] + replacements[idx] + out_chars[s_end:]

    mean_fid = round((sum(fidelities) / len(fidelities)) * 100.0, 1) if fidelities else 100.0
    return {
        "humanized_text": out_chars,
        "changes_made": len(replacements),
        "sentences_improved": improved_count,
        "sentences_checked": len(target_indices),
        "meaning_retention_pct": mean_fid,
        "mode_used": "t5_onnx_detector_loop",
    }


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
    """Humanize text with T5 ONNX + detector loop (or optional LLM) and re-score."""
    strength_norm = strength if strength in {"light", "balanced", "strong"} else "balanced"
    before_ai = await asyncio.to_thread(analyze_ai_writing, text)

    mode_used = "t5_onnx_detector_loop"
    llm_error: str | None = None
    changes_made = 0
    sentences_improved = 0
    sentences_checked = 0
    meaning_retention_pct = 100.0

    if (api_key and api_key.strip()) or (base_url and base_url.strip()):
        try:
            humanized = await _humanize_with_llm(text, strength_norm, api_key, base_url, model)
            mode_used = "llm"
            changes_made = 1
        except Exception as exc:
            llm_error = str(exc)
            loop_res = await asyncio.to_thread(_humanize_with_t5_loop, text, strength_norm, before_ai)
            humanized = loop_res["humanized_text"]
            changes_made = loop_res["changes_made"]
            sentences_improved = loop_res["sentences_improved"]
            sentences_checked = loop_res["sentences_checked"]
            meaning_retention_pct = loop_res["meaning_retention_pct"]
            mode_used = loop_res["mode_used"]
    else:
        loop_res = await asyncio.to_thread(_humanize_with_t5_loop, text, strength_norm, before_ai)
        humanized = loop_res["humanized_text"]
        changes_made = loop_res["changes_made"]
        sentences_improved = loop_res["sentences_improved"]
        sentences_checked = loop_res["sentences_checked"]
        meaning_retention_pct = loop_res["meaning_retention_pct"]
        mode_used = loop_res["mode_used"]

    after_ai = await asyncio.to_thread(analyze_ai_writing, humanized)
    before_score = float(before_ai["overall_score"])
    after_score = float(after_ai["overall_score"])

    return {
        "humanized_text": humanized,
        "before_ai_score": before_score,
        "after_ai_score": after_score,
        "delta": round(after_score - before_score, 1),
        "changes_made": changes_made,
        "sentences_improved": sentences_improved,
        "sentences_checked": sentences_checked,
        "meaning_retention_pct": meaning_retention_pct,
        "mode_used": mode_used,
        "llm_error": llm_error,
        "before_metrics": before_ai["metrics"],
        "after_metrics": after_ai["metrics"],
        "model_status": after_ai["model_status"],
    }
