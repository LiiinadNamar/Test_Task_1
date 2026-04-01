import io
import subprocess
import tempfile
from pathlib import Path


def _extract_pdf_text(raw: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        return ""

    reader = PdfReader(io.BytesIO(raw))
    chunks = []
    for page in reader.pages:
        chunks.append(page.extract_text() or "")
    return "\n".join(chunks).strip()


def _extract_docx_text(raw: bytes) -> str:
    try:
        from docx import Document
    except Exception:
        return ""

    with io.BytesIO(raw) as stream:
        document = Document(stream)
    return "\n".join(p.text for p in document.paragraphs if p.text).strip()


def _extract_doc_text(raw: bytes, suffix: str) -> str:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        cmd = ["textutil", "-convert", "txt", "-stdout", str(tmp_path)]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode == 0:
            return (result.stdout or "").strip()
        return ""
    except Exception:
        return ""
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def extract_text_from_document(filename: str, raw: bytes):
    name = (filename or "uploaded").lower()
    warnings = []

    if name.endswith(".pdf"):
        text = _extract_pdf_text(raw)
        if not text:
            warnings.append("pdf_extraction_failed_or_requires_ocr")
        return text, warnings

    if name.endswith(".docx"):
        text = _extract_docx_text(raw)
        if not text:
            warnings.append("docx_extraction_failed")
        return text, warnings

    if name.endswith(".doc"):
        text = _extract_doc_text(raw, ".doc")
        if not text:
            warnings.append("doc_extraction_failed")
        return text, warnings

    warnings.append("unsupported_file_type")
    return "", warnings
