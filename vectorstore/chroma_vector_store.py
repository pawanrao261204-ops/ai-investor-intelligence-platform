import uuid
from types import SimpleNamespace

import chromadb


class ChromaVectorStore:
    """Local ChromaDB vector store (drop-in replacement for AzureAISearchVectorStore)."""

    def __init__(
        self,
        persist_directory: str = "vectorstore/chroma_data",
        collection_name: str = "investor_docs"
    ) -> None:
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(collection_name)

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company: str,
        year: str,
        source_file: str
    ) -> None:
        """
        Upload chunks to the local Chroma collection.
        """
        ids, documents, metadatas, vectors = [], [], [], []

        for chunk in chunks:
            vector = embeddings.embed_query(chunk.page_content)
            ids.append(str(uuid.uuid4()))
            documents.append(chunk.page_content)
            metadatas.append({
                "company": company,
                "year": str(year),
                "source_file": source_file
            })
            vectors.append(vector)

        self.collection.add(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=vectors
        )

        print(f"Uploaded {len(ids)}/{len(chunks)} chunks.")


class Retriever:
    """Retriever wrapper around a Chroma collection.
    Mirrors the Retriever used in the RAG extractor.
    """

    def __init__(self, collection, embeddings):
        self.collection = collection
        self.embeddings = embeddings

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20
    ) -> list:
        """Retrieve relevant chunks from the local Chroma collection.
        Returns a list of SimpleNamespace objects with `page_content`.
        """
        where = None
        if company and year:
            where = {"$and": [{"company": company}, {"year": str(year)}]}
        elif company:
            where = {"company": company}
        elif year:
            where = {"year": str(year)}

        query_vector = self.embeddings.embed_query(query)

        results = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=where
        )

        documents = []
        for content in results.get("documents", [[]])[0]:
            documents.append(SimpleNamespace(page_content=content))
        return documents