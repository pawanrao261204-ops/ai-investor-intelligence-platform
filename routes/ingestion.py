import shutil
from fastapi import APIRouter, File, UploadFile
from pathlib import Path

from ingestion.semantic_chunker import BatchedOllamaEmbeddings
from vectorstore.chroma_vector_store import ChromaVectorStore
from ingestion.ingest_documents import ingest_document

router = APIRouter()


@router.post("/upload")
async def upload_document(
    file: UploadFile = File(...)
):
    upload_dir = Path("data/raw_pdfs")
    upload_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = upload_dir / file.filename

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(
            file.file,
            buffer
        )

        # Initialize embeddings and vector store
        embeddings = BatchedOllamaEmbeddings(model="nomic-embed-text", batch_size=10)

        vector_store = ChromaVectorStore()

        ingest_document(
            pdf_path=str(file_path),
            embeddings=embeddings,
            vector_store=vector_store
        )

    return {
        "message": "Document uploaded successfully",
        "file_name": file.filename
    }