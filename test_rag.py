# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
from dotenv import load_dotenv
load_dotenv()  # Phải gọi dòng này trước khi import rag_tool

from rag_tool import search_regulations

if __name__ == "__main__":
    print("--- Đang kiểm tra hệ thống RAG quy chế ---")
    
    query = "điều kiện xét học bổng hoặc cảnh báo học vụ là gì?"
    print(f"Câu hỏi: {query}\n")
    
    result = search_regulations.invoke({"query": query})
    print("Kết quả tìm kiếm từ Vector Store:")
    print(result)