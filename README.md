# EduRAG

Chatbot AI & RAG hỗ trợ tra cứu quy chế học vụ và lập lộ trình học tập cho
sinh viên Trường Đại học Công nghệ Thông tin và Truyền thông (ICTU) - Đại
học Thái Nguyên.

Dự án gồm 2 thành phần chính:

- **Tra cứu quy chế bằng RAG (Retrieval-Augmented Generation)**: nạp các
  văn bản quy chế đào tạo (PDF) vào cơ sở dữ liệu vector (ChromaDB), sau đó
  dùng LLM để trả lời câu hỏi của sinh viên dựa trên đúng nội dung quy chế.
- **Lập lộ trình đăng ký môn học (`AcademicScheduler`)**: thuật toán xếp
  lịch nhiều học kỳ dựa trên chương trình khung, môn đã học/trượt/cải
  thiện, GPA và số lần cảnh báo học vụ của sinh viên.

## Mục lục

- [Kiến trúc](#kiến-trúc)
- [Yêu cầu hệ thống](#yêu-cầu-hệ-thống)
- [Cài đặt](#cài-đặt)
- [Cấu hình biến môi trường](#cấu-hình-biến-môi-trường)
- [Cách chạy](#cách-chạy)
- [Chạy kiểm thử (test)](#chạy-kiểm-thử-test)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Giấy phép](#giấy-phép)

## Kiến trúc

```
PDF quy chế (data/*.pdf)
        │
        ▼
   ingest.py  ──►  ChromaDB (./chroma_db, collection "regulations")
        │                        │
        │                        ▼
        │                 rag_tool.py (search_regulations)
        │                        │
        │                        ▼
        │                 rag_chain.py (RAG chain, LLM Qwen2.5-7B-Instruct)
        │
        └── curriculum_ictu.json ──► scheduler.py (AcademicScheduler)
```

## Yêu cầu hệ thống

- Python 3.10 trở lên
- Tài khoản Hugging Face (miễn phí) để lấy API token cho embeddings/LLM

## Cài đặt

```bash
git clone https://github.com/QNga07/EduRAG.git
cd EduRAG

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

## Cấu hình biến môi trường

Tạo file `.env` ở thư mục gốc (xem mẫu `.env.example`):

```
HUGGINGFACEHUB_API_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Lấy token tại: <https://huggingface.co/settings/tokens>

## Cách chạy

1. Đặt các file PDF quy chế vào thư mục `data/`.
2. Nạp dữ liệu vào ChromaDB:

   ```bash
   python ingest.py --data-dir data --reset
   ```

3. Chạy thử chuỗi hỏi-đáp RAG:

   ```bash
   python rag_chain.py
   ```

4. Chạy thử thuật toán lập lộ trình học:

   ```bash
   python scheduler.py
   ```

## Chạy kiểm thử (test)

```bash
python test_scheduler.py
python test_rag.py
```

## Cấu trúc thư mục

```
EduRAG/
├── data/
│   └── curriculum_ictu.json    # Khung chương trình đào tạo ngành CNTT (ICTU)
├── ingest.py                   # Nạp PDF quy chế vào ChromaDB
├── rag_chain.py                # Chuỗi RAG hỏi-đáp (LangChain + Qwen2.5)
├── rag_tool.py                 # Tool tra cứu quy chế (LangChain tool)
├── scheduler.py                # Thuật toán lập lộ trình đăng ký môn học
├── test_rag.py                 # Kiểm thử nhanh RAG
├── test_scheduler.py           # Bộ kiểm thử AcademicScheduler (unittest)
├── requirements.txt
├── .env.example
├── LICENSE
└── README.md
```

## Giấy phép

Dự án được phát hành theo giấy phép [MIT](./LICENSE).
