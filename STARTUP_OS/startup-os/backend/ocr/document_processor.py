"""
StartupOS — Document Intelligence with Docling OCR
Extracts structured text, tables, and entities from PDFs and images.
Falls back to pypdf / pytesseract when Docling is unavailable.
"""
import base64
import io
import time
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentProcessor:
    """
    Multi-backend document processor.
    Priority: Docling → pypdf + pytesseract → base64 text extraction
    """

    def __init__(self):
        self._backends = self._detect_backends()
        logger.info(f"Document processor backends: {self._backends}")

    def _detect_backends(self) -> List[str]:
        available = []
        try:
            import docling  # noqa
            available.append("docling")
        except ImportError:
            pass
        try:
            from pypdf import PdfReader  # noqa
            available.append("pypdf")
        except ImportError:
            pass
        try:
            import pytesseract  # noqa
            available.append("pytesseract")
        except ImportError:
            pass
        available.append("base64_fallback")
        return available

    def process_pdf_bytes(
        self,
        file_bytes: bytes,
        filename: str = "document.pdf",
        extract_tables: bool = True,
        extract_entities: bool = True,
    ) -> Dict[str, Any]:
        """Process a PDF file from bytes."""
        start = time.time()

        if "docling" in self._backends:
            result = self._process_with_docling(file_bytes, filename)
        elif "pypdf" in self._backends:
            result = self._process_with_pypdf(file_bytes)
        else:
            result = self._process_fallback(file_bytes)

        if extract_entities and result.get("text"):
            result["entities"] = self._extract_entities(result["text"])

        if extract_tables and result.get("text"):
            result["tables"] = self._extract_tables(result["text"])

        result["processing_time_ms"] = round((time.time() - start) * 1000, 2)
        result["filename"] = filename
        result["backend_used"] = self._backends[0]
        return result

    def process_base64(
        self,
        b64_data: str,
        doc_type: str = "auto",
        extract_tables: bool = True,
        extract_entities: bool = True,
    ) -> Dict[str, Any]:
        """Process a base64-encoded document."""
        try:
            file_bytes = base64.b64decode(b64_data)
            return self.process_pdf_bytes(
                file_bytes, "uploaded_document.pdf", extract_tables, extract_entities
            )
        except Exception as e:
            return {"error": str(e), "text": "", "pages": 0, "confidence": 0.0}

    def _process_with_docling(self, file_bytes: bytes, filename: str) -> Dict[str, Any]:
        """Use Docling for high-quality extraction."""
        try:
            from docling.document_converter import DocumentConverter
            from docling.datamodel.pipeline_options import PdfPipelineOptions

            options = PdfPipelineOptions()
            options.do_ocr = True
            options.do_table_structure = True

            converter = DocumentConverter()
            with io.BytesIO(file_bytes) as f:
                result = converter.convert(f)

            doc = result.document
            text = doc.export_to_markdown()
            pages = len(doc.pages) if hasattr(doc, "pages") else 1

            tables = []
            if hasattr(doc, "tables"):
                for tbl in doc.tables[:10]:
                    tables.append({"rows": len(tbl.data), "data": str(tbl.data)[:500]})

            return {
                "text": text,
                "pages": pages,
                "tables": tables,
                "confidence": 0.95,
                "format": "markdown",
            }
        except Exception as e:
            logger.warning(f"Docling failed: {e}, falling back to pypdf")
            return self._process_with_pypdf(file_bytes)

    def _process_with_pypdf(self, file_bytes: bytes) -> Dict[str, Any]:
        """Fallback: use pypdf for text extraction."""
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            pages_text = []
            for page in reader.pages:
                pages_text.append(page.extract_text() or "")

            text = "\n\n".join(pages_text)
            return {
                "text": text,
                "pages": len(reader.pages),
                "tables": [],
                "confidence": 0.75,
                "format": "plain",
            }
        except Exception as e:
            logger.warning(f"pypdf failed: {e}")
            return self._process_fallback(file_bytes)

    def _process_fallback(self, file_bytes: bytes) -> Dict[str, Any]:
        """Last resort: try to decode as UTF-8."""
        try:
            text = file_bytes.decode("utf-8", errors="ignore")
            # Filter printable chars
            text = "".join(c for c in text if c.isprintable() or c in "\n\t ")
            return {
                "text": text[:5000],
                "pages": 1,
                "tables": [],
                "confidence": 0.3,
                "format": "raw",
            }
        except Exception:
            return {"text": "", "pages": 0, "tables": [], "confidence": 0.0, "format": "unknown"}

    def _extract_entities(self, text: str) -> Dict[str, List[str]]:
        """Rule-based NER for startup-relevant entities."""
        entities: Dict[str, List[str]] = {
            "companies": [],
            "people": [],
            "money": [],
            "dates": [],
            "emails": [],
            "urls": [],
            "percentages": [],
        }

        # Money: $1M, $500K, $1,000,000
        entities["money"] = re.findall(
            r'\$[\d,]+(?:\.\d+)?(?:K|M|B|T)?|\d+(?:\.\d+)?\s*(?:million|billion|thousand)',
            text, re.IGNORECASE
        )[:20]

        # Percentages
        entities["percentages"] = re.findall(r'\d+(?:\.\d+)?\s*%', text)[:20]

        # Dates
        entities["dates"] = re.findall(
            r'\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4}\b'
            r'|\b\d{1,2}/\d{1,2}/\d{2,4}\b'
            r'|\b(?:20\d{2})\b',
            text
        )[:20]

        # Emails
        entities["emails"] = re.findall(
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b', text
        )[:10]

        # URLs
        entities["urls"] = re.findall(
            r'https?://[^\s<>"{}|\\^`\[\]]+', text
        )[:10]

        # Capitalized proper nouns (simple heuristic)
        cap_words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b', text)
        entities["people"] = [w for w in cap_words if len(w.split()) == 2][:10]
        entities["companies"] = [w for w in cap_words if len(w.split()) >= 2 and "Inc" in w or "LLC" in w or "Ltd" in w][:10]

        # Clean up duplicates
        return {k: list(set(v)) for k, v in entities.items() if v}

    def _extract_tables(self, text: str) -> List[Dict[str, Any]]:
        """Extract markdown-style or pipe-delimited tables."""
        tables = []
        lines = text.split("\n")
        current_table = []

        for line in lines:
            if "|" in line and len(line.strip()) > 3:
                current_table.append(line.strip())
            else:
                if len(current_table) >= 2:
                    tables.append({
                        "row_count": len(current_table),
                        "raw": "\n".join(current_table[:10]),
                        "headers": [h.strip() for h in current_table[0].split("|") if h.strip()],
                    })
                current_table = []

        return tables[:5]  # max 5 tables
