# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
# rag_tool.py
"""
EduRAG project – RAG tool for searching regulatory documents.
Sử dụng ChromaDB + HuggingFaceEmbeddings (miễn phí, offline).
"""

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool

# Global cache cho vectorstore
_vectorstore = None

# Phải dùng cùng model với ingest.py
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def get_vectorstore():
    """Tạo hoặc load ChromaDB với HuggingFace embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory="./chroma_db",
        embedding_function=embeddings,
        collection_name="regulations",
    )
    return vectorstore


def _get_or_create_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = get_vectorstore()
    return _vectorstore

@tool
def search_regulations(query: str) -> str:
    """
    Search the regulatory document database.
    Returns top-3 most relevant chunks as a single text block.
    """
    vs = _get_or_create_vectorstore()
    docs = vs.similarity_search(query, k=3)

    if not docs:
        return "No relevant regulations found."
    
    # Nối nội dung của các đoạn tìm được lại thành một chuỗi văn bản hoàn chỉnh
    return "\n\n".join([doc.page_content for doc in docs])