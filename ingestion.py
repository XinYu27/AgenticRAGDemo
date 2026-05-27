"""
ingestion.py — Document loading, chunking, and vector store management.
Supports PDF, TXT, and plain text string ingestion.
"""

import os
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.embeddings import Embeddings
from typing import List

class GeminiEmbeddingWrapper(Embeddings):
    """
    Wraps GoogleGenerativeAIEmbeddings to fix the batch indexing bug
    with multimodal models like gemini-embedding-2.
    Calls embed_query() per document instead of batching.
    """
    def __init__(self, model: str, api_key: str):
        self._embedder = GoogleGenerativeAIEmbeddings(
            model=model,
            google_api_key=api_key,
        )

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # Embed one at a time to avoid the batch aggregation bug
        return [self._embedder.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embedder.embed_query(text)


def get_embeddings() -> GeminiEmbeddingWrapper:
    return GeminiEmbeddingWrapper(
        model=os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-2"),
        api_key=os.getenv("GEMINI_API_KEY"),
    )


def get_vector_store(persist_dir: Optional[str] = None) -> Chroma:
    persist_dir = persist_dir or os.getenv("CHROMA_PERSIST_DIR", "./vectorstore/chroma_db")
    return Chroma(
        collection_name="agentic_rag",
        embedding_function=get_embeddings(),
        persist_directory=persist_dir,
    )


def load_documents(file_paths: List[str]) -> List[Document]:
    """Load documents from PDF or TXT files."""
    docs = []
    for path in file_paths:
        ext = Path(path).suffix.lower()
        if ext == ".pdf":
            loader = PyPDFLoader(path)
        elif ext == ".txt":
            loader = TextLoader(path, encoding="utf-8")
        else:
            raise ValueError(f"Unsupported file type: {ext}")
        loaded = loader.load()
        # Tag source metadata
        for doc in loaded:
            doc.metadata["source"] = Path(path).name
        docs.extend(loaded)
    return docs


def chunk_documents(
    docs: List[Document],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
) -> List[Document]:
    """Split documents into overlapping chunks for retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or int(os.getenv("CHUNK_SIZE", 500)),
        chunk_overlap=chunk_overlap or int(os.getenv("CHUNK_OVERLAP", 100)),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    # Assign chunk index per source for citation tracking
    source_counters: dict = {}
    for chunk in chunks:
        src = chunk.metadata.get("source", "unknown")
        source_counters[src] = source_counters.get(src, 0) + 1
        chunk.metadata["chunk_index"] = source_counters[src]
    return chunks


def ingest_documents(
    file_paths: List[str],
    persist_dir: Optional[str] = None,
) -> Chroma:
    """Full ingestion pipeline: load → chunk → embed → store."""
    docs = load_documents(file_paths)
    chunks = chunk_documents(docs)
    vs = get_vector_store(persist_dir)
    vs.add_documents(chunks)
    print(f"[Ingestion] Indexed {len(chunks)} chunks from {len(file_paths)} file(s).")
    return vs


def ingest_text(
    text: str,
    source_name: str = "manual_input",
    persist_dir: Optional[str] = None,
) -> Chroma:
    """Ingest raw text directly (useful for demos and testing)."""
    doc = Document(page_content=text, metadata={"source": source_name})
    chunks = chunk_documents([doc])
    vs = get_vector_store(persist_dir)
    vs.add_documents(chunks)
    print(f"[Ingestion] Indexed {len(chunks)} chunks from text input '{source_name}'.")
    return vs
