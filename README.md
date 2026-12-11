# Open-Turnitin

Self-hosted, open-source Turnitin-style **Similarity Check** and **AI Writing Detection** studio built with FastAPI, SQLite Winnowing fingerprinting, academic/web search APIs, and an ONNX RoBERTa neural classifier (`onnx-community/tmr-ai-text-detector-ONNX`).

## Architecture Mapping to Turnitin

| Turnitin Capability | Open-Turnitin Implementation |
|---|---|
| **Document Parsing & Normalization** | Supports `.pdf` (`pypdf`), `.docx` (`word/document.xml`), `.txt`, `.md`, and raw text paste. |
| **Exclusion Filters** | Toggleable masks for quoted passages (`"..."`, `“...”`, `«...»`), bibliography/reference sections, and small matches (`< N` words). |
| **Shingling & Fingerprinting** | Winnowing algorithm (`k=5` word shingles, `w=4` sliding window, BLAKE2b hashes) indexed in SQLite (`data/open_turnitin.db`). |
| **Multi-Tier Source Search** | Concurrent queries across **Local Repository** (Winnowing), **Academic Publications** (OpenAlex, CrossRef, Wikipedia EN/TR), and **Live Web** (DuckDuckGo). |
| **Overlap De-duplication** | Greedy primary-source token ownership prevents double-counting overlapping sources so Similarity % stays accurate (`<= 100%`). |
| **AI Writing Detection** | Sliding-window ONNX inference using `onnx-community/tmr-ai-text-detector-ONNX` (trained on RAID) fused with sentence burstiness, Type-Token Ratio (TTR), Hapax Legomena ratio, and 3-gram repetition. |
| **Bypasser / Integrity Flags** | Flags hidden zero-width characters (`U+200B`, `U+200C`, `U+200D`, `U+FEFF`, `U+00AD`) and mixed Latin/Cyrillic/Greek homoglyph substitutions. |
| **Feedback Studio UI** | Split-screen paper viewer + sidebar scores, layer switcher (`Both`, `Similarity Only`, `AI Writing Only`), clickable numbered badges, and `Print / Save PDF`. |

## Quick Start

```bash
pip install -r requirements.txt
python run.py
```

Open `http://127.0.0.1:8000` in your browser.

> On the first scan, `huggingface_hub` automatically downloads and caches `onnx-community/tmr-ai-text-detector-ONNX` (`onnx/model_quantized.onnx` + `tokenizer.json`). Subsequent scans run offline on CPU via `onnxruntime`.

## API Endpoints

- `GET /api/health` — Engine readiness, AI model status, and repository document count
- `POST /api/analyze` — Multipart form (`file` or `text`, `title`, exclusion flags, search tier flags) returning full highlights, sources, AI sentence scores, and integrity flags
- `GET /api/reports` & `GET /api/reports/{id}` — List and retrieve saved scan reports
- `GET /api/repository`, `POST /api/repository`, `DELETE /api/repository/{id}` — Manage local Winnowing reference documents

## Running Tests

```bash
python -m unittest discover -s tests -v
```
