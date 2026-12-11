"""End-to-end verification tests for Open-Turnitin."""

from __future__ import annotations

import asyncio
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

from fastapi.testclient import TestClient

from backend.ai_detector import analyze_ai_writing, scan_integrity_flags
from backend.humanizer import humanize_text
from backend.main import app
from backend.parser import compute_exclusion_ranges, extract_text
from backend.similarity import analyze_similarity
from backend.storage import add_document, delete_document


def _make_docx_bytes(paragraphs: list[str]) -> bytes:
    p_xml = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{p_xml}</w:body></w:document>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


class OpenTurnitinTests(unittest.TestCase):
    def test_docx_and_exclusions(self) -> None:
        docx_bytes = _make_docx_bytes([
            'In modern systems, "this exact quoted sentence should be excluded when enabled" is noted.',
            "Machine learning systems analyze large textual datasets efficiently.",
            "References",
            "Smith, J. (2024). Sample Academic Reference Entry.",
        ])
        text = extract_text(filename="sample.docx", content_bytes=docx_bytes)
        self.assertIn("Machine learning systems", text)

        ex = compute_exclusion_ranges(text, exclude_quotes=True, exclude_bibliography=True)
        self.assertGreaterEqual(len(ex), 2)

    def test_local_repository_similarity_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test.db"
            source_text = (
                "Large language models generate coherent academic prose by predicting the next token "
                "across massive transformer layers trained on internet corpora. "
                "Winnowing fingerprinting selects the minimum k-gram hash within each sliding window "
                "to detect verbatim and near-verbatim text reuse across large repositories."
            )
            doc = add_document("Reference Paper A", source_text, db_path=db)

            submission = (
                "Large language models generate coherent academic prose by predicting the next token "
                "across massive transformer layers trained on internet corpora. "
                "Completely original concluding sentence written independently by the student."
            )
            res = asyncio.run(
                analyze_similarity(
                    submission,
                    check_web=False,
                    check_academic=False,
                    check_local_repo=True,
                    min_match_words=6,
                    db_path=db,
                )
            )
            self.assertGreater(res["overall_score"], 50.0)
            self.assertLessEqual(res["overall_score"], 100.0)
            self.assertEqual(res["sources"][0]["title"], "Reference Paper A")
            self.assertTrue(res["highlights"])
            self.assertTrue(delete_document(doc["id"], db_path=db))

    def test_live_academic_wikipedia_matching(self) -> None:
        # Exact Wikipedia excerpt about Alan Turing
        excerpt = (
            "Alan Mathison Turing was an English mathematician, computer scientist, logician, "
            "cryptanalyst, philosopher, and theoretical biologist. Turing was highly influential "
            "in the development of theoretical computer science, providing a formalisation of the "
            "concepts of algorithm and computation with the Turing machine."
        )
        res = asyncio.run(
            analyze_similarity(
                excerpt,
                check_web=False,
                check_academic=True,
                check_local_repo=False,
                min_match_words=6,
            )
        )
        self.assertGreater(res["overall_score"], 20.0)
        self.assertTrue(any("Turing" in s["title"] for s in res["sources"]))

    def test_ai_detector_and_integrity_flags(self) -> None:
        bypass_text = "Th\u200bis essay uses\u200b аn invisible ch\u0430racter bypass."
        flags = scan_integrity_flags(bypass_text)
        flag_types = {f["type"] for f in flags}
        self.assertIn("invisible_chars", flag_types)
        self.assertIn("homoglyph_substitution", flag_types)

        ai_like = (
            "Artificial intelligence has transformed numerous industries in recent years, offering "
            "unprecedented efficiency and automation capabilities. Moreover, machine learning algorithms "
            "can process vast datasets to uncover intricate patterns that were previously undetectable. "
            "Consequently, organizations worldwide are increasingly adopting these technologies to "
            "optimize their operational workflows and enhance decision-making processes. Furthermore, "
            "ethical considerations regarding data privacy and algorithmic bias remain critical challenges "
            "that researchers and policymakers must collaboratively address in the coming decades."
        )
        ai_res = analyze_ai_writing(ai_like)
        self.assertIn(ai_res["model_status"], {"onnx_dual_ensemble", "onnx_tmr_loaded"})
        self.assertIn("tmr_avg", ai_res["metrics"])
        self.assertIn("hc3_avg", ai_res["metrics"])
        self.assertGreaterEqual(ai_res["overall_score"], 0.0)
        self.assertTrue(ai_res["sentences"])
        print(
            f"\n[Dual-ONNX] status={ai_res['model_status']} score={ai_res['overall_score']}% "
            f"tmr={ai_res['metrics']['tmr_avg']} hc3={ai_res['metrics']['hc3_avg']}"
        )

    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)
        h = client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.json()["status"], "ok")

        page = client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Open-Turnitin", page.text)

        res = client.post(
            "/api/analyze",
            data={
                "title": "API Smoke Test",
                "text": (
                    "Alan Mathison Turing was an English mathematician, computer scientist, logician, "
                    "cryptanalyst, philosopher, and theoretical biologist. Turing was highly influential "
                    "in the development of theoretical computer science, providing a formalisation of the "
                    "concepts of algorithm and computation with the Turing machine."
                ),
                "check_web": "false",
                "check_academic": "true",
                "check_local_repo": "false",
            },
        )
        self.assertEqual(res.status_code, 200)
        payload = res.json()
        self.assertIn("similarity", payload)
        self.assertIn("ai_detection", payload)

        rep = client.get(f"/api/reports/{payload['id']}")
        self.assertEqual(rep.status_code, 200)

    def test_humanizer_local_and_api(self) -> None:
        sample = (
            "Moreover, artificial intelligence plays a crucial role in modern healthcare systems in 2024; "
            "it enables clinicians to utilize comprehensive diagnostic models with 85% accuracy. Furthermore, "
            "in today's rapidly evolving landscape, organizations leverage numerous automated tools "
            "to enhance patient outcomes. Consequently, it is important to note that ethical oversight remains pivotal."
        )
        res = asyncio.run(humanize_text(sample, strength="balanced"))
        self.assertEqual(res["mode_used"], "t5_onnx_detector_loop")
        self.assertIn("2024", res["humanized_text"])
        self.assertIn("85%", res["humanized_text"])
        self.assertLessEqual(res["after_ai_score"], res["before_ai_score"])
        self.assertIn("meaning_retention_pct", res)
        print(
            f"\n[T5-ONNX-Loop] before={res['before_ai_score']}% -> after={res['after_ai_score']}% "
            f"(improved={res['sentences_improved']}/{res['sentences_checked']}, retention={res['meaning_retention_pct']}%)"
        )

        client = TestClient(app)
        api_res = client.post(
            "/api/humanize",
            json={"text": sample, "strength": "light"},
        )
        self.assertEqual(api_res.status_code, 200)
        body = api_res.json()
        self.assertEqual(body["mode_used"], "t5_onnx_detector_loop")
        self.assertIn("meaning_retention_pct", body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
