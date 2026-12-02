from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from ollama import Client

from vectorstore.chroma_vector_store import ChromaVectorStore, Retriever
from ingestion.semantic_chunker import BatchedOllamaEmbeddings

router = APIRouter()

class ChatRequest(BaseModel):
    question: str
    company: str | None = None
    year: int | None = None

@router.post("/chat")
async def chat(request: ChatRequest):
    try:
        # Initialize vector store, embeddings, and retriever
        embeddings = BatchedOllamaEmbeddings(model="nomic-embed-text", batch_size=10)
        vector_store = ChromaVectorStore()
        retriever = Retriever(vector_store.collection, embeddings)

        # Retrieve relevant context
        if request.company and request.year:
            docs = retriever.invoke(
                query=request.question,
                company=request.company,
                year=request.year
            )
        else:
            docs = retriever.invoke(
                query=request.question
            )
        context = "\n\n".join(doc.page_content for doc in docs)

        # Build chat prompt – include retrieved context and the user question
        prompt = f"You are an expert financial analyst. Use the following context from corporate reports to answer the user's question. If the context does not contain relevant information, politely indicate that you do not have enough data.\n\nContext:\n{context}\n\nUser Question: {request.question}\n\nAnswer:"

        client = Client(host="http://localhost:11434")
        response = client.chat(
            model="phi3",
            messages=[{"role": "user", "content": prompt}]
        )
        answer = response["message"]["content"]
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))