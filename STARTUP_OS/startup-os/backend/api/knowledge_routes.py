"""StartupOS — Knowledge/RAG Routes (Pydantic-validated)"""
from fastapi import APIRouter, HTTPException
from models.schemas import RAGQueryRequest, DocumentUpload
from utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()


@router.post("/query", summary="Query RAG knowledge base")
async def query_knowledge(body: RAGQueryRequest):
    """Semantic search over the startup knowledge base using LlamaIndex."""
    try:
        from rag.rag_engine import RAGEngine
        return RAGEngine().query(body.query, top_k=body.top_k)
    except Exception as exc:
        logger.error(f"RAG query failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.post("/ingest", summary="Ingest a document into knowledge base")
async def ingest_document(body: DocumentUpload):
    """Add a custom document to the RAG knowledge base."""
    try:
        from rag.rag_engine import RAGEngine
        doc_id = RAGEngine().ingest_document(
            title=body.title,
            content=body.content or "",
            tags=body.tags,
            source="user",
        )
        return {"message": "Document ingested", "doc_id": doc_id}
    except Exception as exc:
        logger.error(f"RAG ingest failed: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/documents", summary="List knowledge base documents")
async def list_documents():
    from rag.rag_engine import KNOWLEDGE_BASE
    return {
        "documents": [{"id": d["id"], "title": d["title"], "tags": d["tags"]} for d in KNOWLEDGE_BASE],
        "total": len(KNOWLEDGE_BASE),
    }
