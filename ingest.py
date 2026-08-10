# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
# ingest.py
"""
Nạp các file PDF từ thư mục data/ vào ChromaDB.
Dùng HuggingFaceEmbeddings miễn phí (không cần API key).
Sử dụng RecursiveCharacterTextSplitter với chunk_size=500, chunk_overlap=50.
Collection: "regulations".
"""

import os
import argparse
from dotenv import load_dotenv

# Load biến môi trường (nếu có dùng cho mục đích khác, không bắt buộc cho embeddings này)
load_dotenv()

from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders.pdf import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# Cấu hình
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "regulations"
DATA_DIR = "./data"

# Sử dụng mô hình sentence-transformers nhẹ, hỗ trợ tiếng Việt tốt
EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents(data_dir: str):
    """Load tất cả file PDF trong thư mục."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Thư mục '{data_dir}' không tồn tại.")

    loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        show_progress=True,
    )
    docs = loader.load()
    print(f"Đã tải {len(docs)} trang từ các file PDF.")
    return docs


def split_documents(docs, chunk_size=500, chunk_overlap=50):
    """Chia nhỏ tài liệu thành các chunk."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Đã chia thành {len(chunks)} chunks.")
    return chunks


def ingest_to_chroma(chunks, persist_directory=CHROMA_DIR, collection_name=COLLECTION_NAME, reset=False):
    """Nhúng và lưu vào ChromaDB. Nếu reset=True, xóa collection cũ trước."""
    # Khởi tạo embeddings miễn phí (tải model lần đầu nếu chưa có)
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)

    # Nếu reset, xóa thư mục chroma_db cũ
    if reset and os.path.exists(persist_directory):
        import shutil
        shutil.rmtree(persist_directory)
        print(f"Đã xóa ChromaDB cũ tại '{persist_directory}'.")

    # Tạo vectorstore và lưu
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    print(f"Đã lưu {len(chunks)} chunks vào collection '{collection_name}' tại '{persist_directory}'.")


def main():
    parser = argparse.ArgumentParser(description="Nạp dữ liệu PDF vào ChromaDB cho EduRAG.")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Đường dẫn thư mục chứa PDF")
    parser.add_argument("--reset", action="store_true", help="Xóa collection cũ trước khi nạp mới")
    args = parser.parse_args()

    docs = load_documents(args.data_dir)
    if not docs:
        print("Không tìm thấy tài liệu PDF nào.")
        return

    chunks = split_documents(docs)
    ingest_to_chroma(chunks, reset=args.reset)


if __name__ == "__main__":
    main()