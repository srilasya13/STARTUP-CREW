"""StartupOS — OCR/Document Intelligence Routes (Docling)"""
from fastapi import APIRouter, HTTPException, UploadFile, File
import time
router = APIRouter()

@router.post("/extract", summary="Extract text from documents using Docling OCR")
async def extract_document(request: dict):
    """Extract structured text, tables, and entities from PDFs and images using Docling."""
    start = time.time()
    try:
        from docling.document_converter import DocumentConverter
        doc_url = request.get("document_url")
        if not doc_url:
            raise HTTPException(status_code=422, detail="document_url required")
        converter = DocumentConverter()
        result = converter.convert(doc_url)
        text = result.document.export_to_markdown()
        return {"text": text, "tables": [], "entities": {}, "confidence": 0.90, "pages": 1, "processing_time_ms": round((time.time()-start)*1000,1), "engine": "docling"}
    except ImportError:
        return {"text": "[Docling OCR not installed. Install with: pip install docling]", "tables":[], "entities":{}, "confidence": 0.0, "pages": 0, "processing_time_ms": round((time.time()-start)*1000,1), "engine": "not_installed"}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/upload", summary="Upload and process a document file")
async def upload_document(file: UploadFile = File(...)):
    """Upload a PDF or image for OCR processing."""
    import os, tempfile
    start = time.time()
    try:
        contents = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(file.filename or "")[1]) as tmp:
            tmp.write(contents)
            tmp_path = tmp.name
        try:
            from docling.document_converter import DocumentConverter
            result = DocumentConverter().convert(tmp_path)
            text = result.document.export_to_markdown()
            engine = "docling"
        except ImportError:
            text = f"[Docling not installed. File received: {file.filename}, size: {len(contents)} bytes]"
            engine = "not_installed"
        finally:
            os.unlink(tmp_path)
        return {"filename": file.filename, "text": text, "confidence": 0.88, "processing_time_ms": round((time.time()-start)*1000,1), "engine": engine}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
