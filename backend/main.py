"""FastAPI application for Open-Turnitin (Similarity + AI Writing Detection)."""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.ai_detector import analyze_ai_writing, is_ai_model_loaded
from backend.humanizer import humanize_text
from backend.parser import compute_exclusion_ranges, extract_text, tokenize_with_offsets
from backend.similarity import analyze_similarity
from backend.storage import (
    add_document,
    count_documents,
    delete_document,
    get_report,
    list_documents,
    list_reports,
    save_report,
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = FastAPI(title="Open-Turnitin", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _as_bool(val: str | bool) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in {"1", "true", "yes", "on"}


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(FRONTEND_DIR / "index.html"))


@app.get("/api/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "ai_model_loaded": is_ai_model_loaded(),
        "repo_count": count_documents(),
    }


@app.post("/api/analyze")
async def analyze_document(
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    title: Optional[str] = Form(default=None),
    exclude_quotes: str = Form(default="false"),
    exclude_bibliography: str = Form(default="false"),
    exclude_small_matches: str = Form(default="true"),
    min_match_words: int = Form(default=8),
    check_web: str = Form(default="true"),
    check_academic: str = Form(default="true"),
    check_local_repo: str = Form(default="true"),
    save_to_repo: str = Form(default="false"),
) -> dict[str, object]:
    content_bytes = await file.read() if file is not None else None
    filename = file.filename if file is not None else None
    extracted = extract_text(filename=filename, content_bytes=content_bytes, raw_text=text)
    if not extracted or len(extracted.strip()) < 20:
        raise HTTPException(
            status_code=400,
            detail="Please provide a file (.pdf, .docx, .txt, .md) or at least 20 characters of text.",
        )

    doc_title = (title or "").strip() or (filename or "Untitled Submission")
    ex_quotes = _as_bool(exclude_quotes)
    ex_bib = _as_bool(exclude_bibliography)
    ex_small = _as_bool(exclude_small_matches)
    do_web = _as_bool(check_web)
    do_acad = _as_bool(check_academic)
    do_repo = _as_bool(check_local_repo)
    do_save_repo = _as_bool(save_to_repo)

    exclusions = compute_exclusion_ranges(
        extracted,
        exclude_quotes=ex_quotes,
        exclude_bibliography=ex_bib,
    )

    sim_task = asyncio.create_task(
        analyze_similarity(
            extracted,
            exclude_quotes=ex_quotes,
            exclude_bibliography=ex_bib,
            exclude_small_matches=ex_small,
            min_match_words=max(4, min(50, int(min_match_words))),
            check_web=do_web,
            check_academic=do_acad,
            check_local_repo=do_repo,
            exclusions=exclusions,
        )
    )
    ai_task = asyncio.to_thread(analyze_ai_writing, extracted)

    similarity_res, ai_res = await asyncio.gather(sim_task, ai_task)

    words = tokenize_with_offsets(extracted)
    word_count = len(words)
    report_id = uuid.uuid4().hex[:12]
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

    report: dict[str, object] = {
        "id": report_id,
        "title": doc_title,
        "filename": filename or "",
        "text": extracted,
        "word_count": word_count,
        "char_count": len(extracted),
        "created_at": created_at,
        "filters": {
            "exclude_quotes": ex_quotes,
            "exclude_bibliography": ex_bib,
            "exclude_small_matches": ex_small,
            "min_match_words": min_match_words,
            "check_web": do_web,
            "check_academic": do_acad,
            "check_local_repo": do_repo,
        },
        "exclusions": [{"start": s, "end": e} for s, e in exclusions],
        "similarity": similarity_res,
        "ai_detection": ai_res,
    }

    save_report(report)
    if do_save_repo:
        add_document(title=doc_title, text=extracted, filename=filename)

    return report


@app.get("/api/reports")
def get_reports() -> list[dict[str, object]]:
    return list_reports()


@app.get("/api/reports/{report_id}")
def get_report_by_id(report_id: str) -> dict[str, object]:
    report = get_report(report_id)
    if not report:
        raise HTTPException(status_code=404, detail="Report not found.")
    return report


@app.get("/api/repository")
def get_repository_docs() -> list[dict[str, object]]:
    return list_documents()


@app.post("/api/repository")
async def add_repository_doc(
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    title: Optional[str] = Form(default=None),
) -> dict[str, object]:
    content_bytes = await file.read() if file is not None else None
    filename = file.filename if file is not None else None
    extracted = extract_text(filename=filename, content_bytes=content_bytes, raw_text=text)
    if not extracted or len(extracted.strip()) < 20:
        raise HTTPException(status_code=400, detail="Document text is too short to index.")
    doc_title = (title or "").strip() or (filename or "Indexed Reference")
    return add_document(title=doc_title, text=extracted, filename=filename)


@app.delete("/api/repository/{doc_id}")
def remove_repository_doc(doc_id: int) -> dict[str, object]:
    if not delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return {"deleted": True, "id": doc_id}


@app.post("/api/humanize")
async def humanize_endpoint(request: Request) -> dict[str, object]:
    ctype = (request.headers.get("content-type") or "").lower()
    if "application/json" in ctype:
        data = await request.json()
    else:
        form = await request.form()
        data = dict(form)

    text = str(data.get("text") or "").strip()
    if len(text) < 20:
        raise HTTPException(
            status_code=400,
            detail="Doğallaştırmak için en az 20 karakter metin girin.",
        )

    strength = str(data.get("strength") or "balanced")
    api_key = str(data.get("api_key") or "").strip() or None
    base_url = str(data.get("base_url") or "").strip() or None
    model = str(data.get("model") or "").strip() or None

    return await humanize_text(
        text=text,
        strength=strength,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )
