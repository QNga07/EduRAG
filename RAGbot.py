from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

from langchain_community.vectorstores import FAISS

FAISS_INDEX_DIR = "faiss_index"

# ===========================
# Embedding bằng BGE-M3
# ===========================

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    model_kwargs={
        "device": "cpu"      # đổi thành "cuda" nếu dùng GPU
    },
    encode_kwargs={
        "normalize_embeddings": True
    }
)

if os.path.exists(os.path.join(FAISS_INDEX_DIR, "index.faiss")):
    print(f"Đã tìm thấy FAISS index tại '{FAISS_INDEX_DIR}', bỏ qua bước tạo lại.")
else:
    loader = DirectoryLoader(
        path="./papers",
        glob="**/*.*",
        loader_cls=UnstructuredFileLoader,
        show_progress=True,
        use_multithreading=True,
    )

    docs = loader.load()

    MARKDOWN_SEPARATORS = [
        "\n#{1,6} ",
        "```\n",
        "\n\\*\\*\\*+\n",
        "\n---+ \n",
        "\n___+\n",
        "\n\n",
        "\n",
        " ",
        "",
    ]

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS,
    )

    splits = text_splitter.split_documents(docs)

    print("Đang tạo Vector Database...")

    vector_db = FAISS.from_documents(
        documents=splits,
        embedding=embeddings
    )

    vector_db.save_local(FAISS_INDEX_DIR)

    print("Đã lưu FAISS thành công!")

db = FAISS.load_local(
    FAISS_INDEX_DIR,
    embeddings,
    allow_dangerous_deserialization=True
)

retriever = db.as_retriever(
    search_kwargs={"k": 3}
)

load_dotenv()

# Khởi tạo LLM Gemini Flash (temperature thấp để câu trả lời bám sát tài liệu)
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)

# Khởi tạo mảng lưu trữ lịch sử trò chuyện
chat_history = []

# ==========================================
# PHẦN 2: THIẾT LẬP PROMPT & BỘ NHỚ
# ==========================================

# A. Prompt phụ: Viết lại câu hỏi dựa trên lịch sử
contextualize_q_system_prompt = (
    "Dựa vào lịch sử trò chuyện và câu hỏi mới nhất của người dùng "
    "(có thể liên quan đến ngữ cảnh trước đó), hãy viết lại một câu hỏi độc lập "
    "có thể hiểu được mà không cần đọc lại lịch sử. Đừng trả lời câu hỏi, "
    "chỉ viết lại nó cho rõ nghĩa nếu cần, ngược lại hãy trả về nguyên bản."
)

contextualize_q_prompt = ChatPromptTemplate.from_messages([
    ("system", contextualize_q_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# Nâng cấp Retriever để nó biết đọc lịch sử
history_aware_retriever = create_history_aware_retriever(
    llm, retriever, contextualize_q_prompt
)

# B. Prompt chính: Trả lời câu hỏi
qa_system_prompt = (
    "Bạn là một trợ lý ảo thân thiện và chính xác, chuyên giải đáp thắc mắc cho sinh viên. "
    "Tuyệt đối CHỈ SỬ DỤNG CÁC THÔNG TIN TRONG PHẦN [NGỮ CẢNH] để trả lời. "
    "Trình bày rõ ràng, dễ hiểu. Nếu thông tin không có trong ngữ cảnh, hãy nói: "
    "'Xin lỗi, tôi không tìm thấy thông tin này trong Sổ tay sinh viên.'\n\n"
    "[NGỮ CẢNH]:\n{context}"
)

qa_prompt = ChatPromptTemplate.from_messages([
    ("system", qa_system_prompt),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

# ==========================================
# PHẦN 3: KẾT NỐI CHUỖI RAG
# ==========================================

# Tạo chuỗi xử lý tài liệu -> LLM
question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

# Tạo chuỗi RAG hoàn chỉnh tổng hợp tất cả các bước
rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

# ==========================================
# PHẦN 4: VÒNG LẶP GIAO TIẾP VỚI NGƯỜI DÙNG
# ==========================================

print("\n" + "="*50)
print("  CHATBOT SỔ TAY SINH VIÊN ĐÃ SẴN SÀNG!  ")
print("  (Gõ 'thoát' để kết thúc chương trình)  ")
print("="*50 + "\n")

while True:
    try:
        question = input("Bạn: ")
    except (EOFError, KeyboardInterrupt):
        print("\n\nChatbot: Tạm biệt! Chúc bạn học tập tốt.\n")
        break

    if question.lower().strip().lstrip('﻿') == 'thoát':
        print("\nChatbot: Tạm biệt! Chúc bạn học tập tốt.\n")
        break
        
    print("Chatbot: Đang tra cứu thông tin...")
    
    # Thực thi chuỗi RAG
    try:
        response = rag_chain.invoke({
    "input": question,
    "chat_history": chat_history  # Sửa dấu cách thành dấu gạch dưới (_)
})
        
        answer = response["answer"]
        
        # In câu trả lời
        print("\nChatbot:", answer)
        print("-" * 50 + "\n")
        
        # Lưu lại lịch sử hội thoại cho câu hỏi tiếp theo
        chat_history.extend([
            HumanMessage(content=question),
            AIMessage(content=answer)
        ])
        
    except Exception as e:
        print(f"\n[Lỗi]: Đã xảy ra sự cố khi kết nối với API: {e}\n")