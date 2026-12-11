"""Hybrid AI writing detector: Dual-ONNX RoBERTa ensemble (TMR + ChatGPT-RoBERTa) + stylometry + integrity bypass flags."""

from __future__ import annotations

import math
import re
import threading
from collections import Counter
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from backend.parser import split_sentences, tokenize_with_offsets

TMR_MODEL_REPO = "onnx-community/tmr-ai-text-detector-ONNX"
HC3_MODEL_REPO = "onnx-community/chatgpt-detector-roberta-ONNX"
MODEL_REPO = "TMR-RAID + ChatGPT-RoBERTa (Dual ONNX)"
MODEL_FILENAME = "onnx/model_quantized.onnx"
TOKENIZER_FILENAME = "tokenizer.json"

_INVISIBLE_CHARS = {
    "\u200b": "Zero-Width Space",
    "\u200c": "Zero-Width Non-Joiner",
    "\u200d": "Zero-Width Joiner",
    "\ufeff": "Byte Order Mark (BOM)",
    "\u00ad": "Soft Hyphen",
    "\u2060": "Word Joiner",
}

_CYRILLIC_GREEK_RE = re.compile(r"[\u0400-\u04FF\u0370-\u03FF]")
_LATIN_RE = re.compile(r"[A-Za-zçğıöşüÇĞİÖŞÜ]")


def scan_integrity_flags(text: str) -> list[dict[str, Any]]:
    """Detect hidden zero-width characters and mixed-script homoglyph bypass tricks."""
    flags: list[dict[str, Any]] = []

    inv_counts: dict[str, int] = {}
    for ch in text:
        if ch in _INVISIBLE_CHARS:
            inv_counts[ch] = inv_counts.get(ch, 0) + 1
    if inv_counts:
        total_inv = sum(inv_counts.values())
        names = ", ".join(_INVISIBLE_CHARS[c] for c in inv_counts)
        flags.append(
            {
                "type": "invisible_chars",
                "severity": "high",
                "count": total_inv,
                "message": f"Detected {total_inv} hidden invisible character(s) ({names}) often used to evade text/AI detectors.",
            }
        )

    mixed_words = 0
    for tok in re.findall(r"\S+", text):
        if _LATIN_RE.search(tok) and _CYRILLIC_GREEK_RE.search(tok):
            mixed_words += 1
    if mixed_words:
        flags.append(
            {
                "type": "homoglyph_substitution",
                "severity": "high",
                "count": mixed_words,
                "message": f"Detected {mixed_words} word(s) mixing Latin and Cyrillic/Greek homoglyph characters.",
            }
        )

    return flags


def _clean_for_model(text: str) -> str:
    for ch in _INVISIBLE_CHARS:
        text = text.replace(ch, "")
    return text


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


class ONNXRoBERTaDetector:
    """Lazy-loaded ONNX runtime wrapper for RoBERTa-based AI text detectors."""

    def __init__(
        self,
        repo_id: str,
        model_filename: str = MODEL_FILENAME,
        tokenizer_filename: str = TOKENIZER_FILENAME,
        ai_label_index: int = 1,
    ) -> None:
        self.repo_id = repo_id
        self.model_filename = model_filename
        self.tokenizer_filename = tokenizer_filename
        self.ai_label_index = ai_label_index
        self._lock = threading.Lock()
        self._session: ort.InferenceSession | None = None
        self._tokenizer: Tokenizer | None = None
        self._input_names: set[str] = set()
        self._load_error: str | None = None
        self._attempted = False

    @property
    def is_loaded(self) -> bool:
        return self._session is not None and self._tokenizer is not None

    @property
    def load_error(self) -> str | None:
        return self._load_error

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
                tok_path = hf_hub_download(repo_id=self.repo_id, filename=self.tokenizer_filename)
                model_path = hf_hub_download(repo_id=self.repo_id, filename=self.model_filename)
                tokenizer = Tokenizer.from_file(tok_path)
                tokenizer.enable_truncation(max_length=512)
                session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
                self._tokenizer = tokenizer
                self._session = session
                self._input_names = {inp.name for inp in session.get_inputs()}
                self._load_error = None
                return True
            except Exception as exc:
                self._load_error = str(exc)
                return False

    def predict_ai_prob(self, text: str) -> float:
        if not self.ensure_loaded():
            raise RuntimeError(self._load_error or "ONNX model unavailable")
        assert self._tokenizer is not None and self._session is not None

        enc = self._tokenizer.encode(_clean_for_model(text))
        input_ids = np.array([enc.ids], dtype=np.int64)
        attention_mask = np.array([enc.attention_mask], dtype=np.int64)

        feeds: dict[str, np.ndarray] = {"input_ids": input_ids}
        if "attention_mask" in self._input_names:
            feeds["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

        logits = self._session.run(None, feeds)[0]
        probs = _softmax(logits)
        return float(probs[0][self.ai_label_index])


_TMR_DETECTOR = ONNXRoBERTaDetector(TMR_MODEL_REPO, MODEL_FILENAME, TOKENIZER_FILENAME, ai_label_index=1)
_HC3_DETECTOR = ONNXRoBERTaDetector(HC3_MODEL_REPO, MODEL_FILENAME, TOKENIZER_FILENAME, ai_label_index=1)
_DETECTOR = _TMR_DETECTOR


def is_ai_model_loaded() -> bool:
    return _TMR_DETECTOR.is_loaded or _HC3_DETECTOR.is_loaded


def warmup_ai_model() -> bool:
    tmr_ok = _TMR_DETECTOR.ensure_loaded()
    hc3_ok = _HC3_DETECTOR.ensure_loaded()
    return tmr_ok or hc3_ok


def predict_ensemble_prob(text: str) -> float:
    """Predict blended AI probability using both ONNX detectors when available."""
    tmr_ok = _TMR_DETECTOR.ensure_loaded()
    hc3_ok = _HC3_DETECTOR.ensure_loaded()
    if tmr_ok and hc3_ok:
        # HC3 is outdated (near-zero on modern LLM text); it may only raise the score, never dilute TMR.
        return max(_TMR_DETECTOR.predict_ai_prob(text), _HC3_DETECTOR.predict_ai_prob(text))
    if tmr_ok:
        return _TMR_DETECTOR.predict_ai_prob(text)
    if hc3_ok:
        return _HC3_DETECTOR.predict_ai_prob(text)
    raise RuntimeError("No ONNX AI detector available")


def _compute_stylometry(text: str, sentences: list[dict[str, Any]]) -> dict[str, float]:
    """Compute Turnitin-aligned stylometric indicators (burstiness, TTR, hapax, 3-gram rep)."""
    words = [w for w, _, _ in tokenize_with_offsets(_clean_for_model(text))]
    total_words = len(words)
    if total_words == 0:
        return {
            "burstiness": 0.0,
            "ttr": 0.0,
            "hapax_ratio": 0.0,
            "trigram_repetition": 0.0,
            "stylometric_ai_signal": 0.0,
        }

    lengths = [s["word_count"] for s in sentences] or [total_words]
    mean_len = sum(lengths) / len(lengths)
    var = sum((x - mean_len) ** 2 for x in lengths) / max(len(lengths), 1)
    std_len = math.sqrt(var)
    burstiness = (std_len / mean_len) if mean_len > 0 else 0.0

    counts = Counter(words)
    ttr = len(counts) / total_words
    hapax = sum(1 for _, c in counts.items() if c == 1) / total_words

    if total_words >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(total_words - 2)]
        tg_counts = Counter(trigrams)
        repeated_tg = sum(c - 1 for c in tg_counts.values() if c > 1)
        trigram_rep = repeated_tg / max(len(trigrams), 1)
    else:
        trigram_rep = 0.0

    # Lower burstiness (uniform sentence length) + lower hapax + repeated 3-grams suggest synthetic prose
    burstiness_sig = max(0.0, min(1.0, (0.65 - burstiness) / 0.55))
    hapax_sig = max(0.0, min(1.0, (0.65 - hapax) / 0.45))
    rep_sig = max(0.0, min(1.0, trigram_rep * 4.0))
    signal = 0.50 * burstiness_sig + 0.30 * hapax_sig + 0.20 * rep_sig

    return {
        "burstiness": round(burstiness, 3),
        "ttr": round(ttr, 3),
        "hapax_ratio": round(hapax, 3),
        "trigram_repetition": round(trigram_rep, 3),
        "stylometric_ai_signal": round(signal, 3),
    }


def _build_windows(sentences: list[dict[str, Any]], max_words: int = 140) -> list[list[int]]:
    """Group sentence indices into overlapping windows of ~140 words."""
    if not sentences:
        return []
    windows: list[list[int]] = []
    n = len(sentences)
    i = 0
    while i < n:
        w_sum = 0
        idxs: list[int] = []
        j = i
        while j < n and (w_sum + sentences[j]["word_count"] <= max_words or not idxs):
            idxs.append(j)
            w_sum += sentences[j]["word_count"]
            j += 1
        windows.append(idxs)
        if j >= n:
            break
        # Stride roughly half the window for smooth sentence attribution
        step = max(1, len(idxs) // 2)
        i += step
    return windows


def analyze_ai_writing(text: str) -> dict[str, Any]:
    """Run ONNX RoBERTa sliding-window inference + stylometric analysis + bypass detection."""
    integrity_flags = scan_integrity_flags(text)
    sentences = split_sentences(text)
    metrics = _compute_stylometry(text, sentences)
    words = tokenize_with_offsets(_clean_for_model(text))
    total_words = len(words)

    if not sentences or total_words == 0:
        return {
            "overall_score": 0.0,
            "model_status": "empty_document",
            "model_name": MODEL_REPO,
            "low_word_count_warning": True,
            "integrity_flags": integrity_flags,
            "metrics": metrics,
            "sentences": [],
        }

    tmr_ready = _TMR_DETECTOR.ensure_loaded()
    hc3_ready = _HC3_DETECTOR.ensure_loaded()
    sent_tmr_scores: list[list[float]] = [[] for _ in sentences]
    sent_hc3_scores: list[list[float]] = [[] for _ in sentences]

    if tmr_ready or hc3_ready:
        windows = _build_windows(sentences, max_words=140)
        for idxs in windows:
            win_text = " ".join(sentences[k]["text"] for k in idxs)
            if tmr_ready:
                try:
                    tmr_p = _TMR_DETECTOR.predict_ai_prob(win_text)
                    for k in idxs:
                        sent_tmr_scores[k].append(tmr_p)
                except Exception:
                    tmr_ready = False
            if hc3_ready:
                try:
                    hc3_p = _HC3_DETECTOR.predict_ai_prob(win_text)
                    for k in idxs:
                        sent_hc3_scores[k].append(hc3_p)
                except Exception:
                    hc3_ready = False

    if tmr_ready and hc3_ready:
        model_status = "onnx_dual_ensemble"
        model_name = MODEL_REPO
    elif tmr_ready:
        model_status = "onnx_tmr_loaded"
        model_name = TMR_MODEL_REPO
    elif hc3_ready:
        model_status = "onnx_hc3_loaded"
        model_name = HC3_MODEL_REPO
    else:
        model_status = "fallback_stylometry"
        model_name = "stylometric-fallback"

    stylo_sig = metrics["stylometric_ai_signal"]

    scored_sentences: list[dict[str, Any]] = []
    ai_word_equiv = 0.0
    tmr_all: list[float] = []
    hc3_all: list[float] = []

    for idx, sent in enumerate(sentences):
        tmr_vals = sent_tmr_scores[idx]
        hc3_vals = sent_hc3_scores[idx]
        tmr_p = (sum(tmr_vals) / len(tmr_vals)) if tmr_vals else None
        hc3_p = (sum(hc3_vals) / len(hc3_vals)) if hc3_vals else None

        if tmr_p is not None and hc3_p is not None:
            neural_prob = max(tmr_p, hc3_p)
            combined = 0.82 * neural_prob + 0.18 * stylo_sig
            tmr_all.append(tmr_p)
            hc3_all.append(hc3_p)
        elif tmr_p is not None:
            neural_prob = tmr_p
            combined = 0.82 * tmr_p + 0.18 * stylo_sig
            tmr_all.append(tmr_p)
        elif hc3_p is not None:
            neural_prob = hc3_p
            combined = 0.82 * hc3_p + 0.18 * stylo_sig
            hc3_all.append(hc3_p)
        else:
            neural_prob = stylo_sig
            combined = stylo_sig

        combined = max(0.0, min(1.0, combined))
        if combined >= 0.65:
            label = "ai"
            ai_word_equiv += sent["word_count"]
        elif combined >= 0.45:
            label = "mixed"
            ai_word_equiv += 0.5 * sent["word_count"]
        else:
            label = "human"

        scored_sentences.append(
            {
                "start": sent["start"],
                "end": sent["end"],
                "word_count": sent["word_count"],
                "neural_prob": round(neural_prob, 3),
                "ai_prob": round(combined, 3),
                "label": label,
            }
        )

    metrics["tmr_avg"] = round(sum(tmr_all) / len(tmr_all), 3) if tmr_all else None
    metrics["hc3_avg"] = round(sum(hc3_all) / len(hc3_all), 3) if hc3_all else None

    sent_word_sum = max(sum(s["word_count"] for s in sentences), 1)
    overall_score = round((ai_word_equiv / sent_word_sum) * 100.0, 1)

    return {
        "overall_score": min(100.0, overall_score),
        "model_status": model_status,
        "model_name": model_name,
        "low_word_count_warning": total_words < 150,
        "integrity_flags": integrity_flags,
        "metrics": metrics,
        "sentences": scored_sentences,
    }
