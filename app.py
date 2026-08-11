import os

import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import DirectoryLoader, UnstructuredFileLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

PAPERS_DIR = "papers"
FAISS_INDEX_DIR = "faiss_index"
UPLOAD_PASSWORD = os.environ.get("UPLOAD_PASSWORD", "").strip()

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

st.set_page_config(
    page_title="Chatbot Sổ Tay Sinh Viên",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Be+Vietnam+Pro:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Be Vietnam Pro', sans-serif;
}

#MainMenu, footer, header {visibility: hidden;}

.stApp {
    background:
        radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.07), transparent 42%),
        radial-gradient(circle at 88% 8%, rgba(59, 130, 246, 0.07), transparent 38%);
}

.block-container {
    padding-top: 1.5rem;
    max-width: 900px;
}

/* ---------- Hero ---------- */
.hero {
    position: relative;
    overflow: hidden;
    background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 55%, #3b82f6 100%);
    padding: 2rem 2.25rem;
    border-radius: 20px;
    color: white;
    margin-bottom: 1.75rem;
    box-shadow: 0 12px 32px rgba(30, 58, 138, 0.28);
}
.hero::before, .hero::after {
    content: "";
    position: absolute;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.10);
    pointer-events: none;
}
.hero::before { width: 200px; height: 200px; top: -90px; right: -50px; }
.hero::after { width: 120px; height: 120px; bottom: -60px; right: 110px; background: rgba(255, 255, 255, 0.08); }

.hero-row { position: relative; z-index: 1; display: flex; align-items: center; gap: 1rem; }
.hero-emoji {
    font-size: 2.5rem;
    line-height: 1;
    filter: drop-shadow(0 4px 10px rgba(0, 0, 0, 0.2));
    animation: float 3s ease-in-out infinite;
}
.hero h1 {
    margin: 0;
    font-size: 1.7rem;
    font-weight: 800;
    letter-spacing: -0.01em;
    color: white;
}
.hero p {
    margin: 0.35rem 0 0 0;
    opacity: 0.92;
    font-size: 0.95rem;
}
@keyframes float {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-6px); }
}

/* ---------- Chat messages ---------- */
[data-testid="stChatMessage"] {
    border-radius: 16px;
    padding: 0.4rem 0.7rem;
    margin-bottom: 0.4rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
    animation: fadeInUp 0.3s ease both;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: linear-gradient(135deg, #eff6ff, #dbeafe);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
    background: #ffffff;
    border: 1px solid rgba(37, 99, 235, 0.10);
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

/* ---------- Chat input ---------- */
[data-testid="stChatInput"] {
    border-radius: 16px;
    box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
}

/* ---------- Buttons ---------- */
.stButton button {
    border-radius: 10px;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.stButton button:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 10px rgba(37, 99, 235, 0.18);
}

/* ---------- Suggested questions ---------- */
.suggest-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: #475569;
    margin: 0.75rem 0 0.5rem 0;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    border-right: 1px solid rgba(120, 120, 120, 0.15);
}

.doc-chip {
    display: inline-block;
    background: rgba(37, 99, 235, 0.12);
    color: #2563eb;
    border-radius: 999px;
    padding: 0.2rem 0.7rem;
    font-size: 0.8rem;
    margin: 0.15rem 0.25rem 0.15rem 0;
    transition: background 0.15s ease;
}
.doc-chip:hover {
    background: rgba(37, 99, 235, 0.2);
}

/* ---------- Empty states ---------- */
.empty-state {
    text-align: center;
    padding: 3rem 1.5rem;
    border: 1px dashed rgba(120, 120, 120, 0.35);
    border-radius: 16px;
    opacity: 0.9;
}
.empty-state .big-icon {
    font-size: 2.6rem;
    display: inline-block;
    animation: bounce 2.2s ease-in-out infinite;
}
@keyframes bounce {
    0%, 100% { transform: translateY(0); }
    50% { transform: translateY(-8px); }
}

/* ---------- Scrollbar ---------- */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(37, 99, 235, 0.25); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(37, 99, 235, 0.4); }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Đang tải mô hình embedding (BGE-M3)...")
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="BAAI/bge-m3",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@st.cache_resource(show_spinner=False)
def get_llm():
    return ChatGoogleGenerativeAI(model="gemini-flash-latest", temperature=0.2)


def split_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
        add_start_index=True,
        strip_whitespace=True,
        separators=MARKDOWN_SEPARATORS,
    )
    return text_splitter.split_documents(docs)


def load_or_build_vector_db(embeddings):
    if os.path.exists(os.path.join(FAISS_INDEX_DIR, "index.faiss")):
        return FAISS.load_local(FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True)

    if not os.path.isdir(PAPERS_DIR) or not os.listdir(PAPERS_DIR):
        return None

    loader = DirectoryLoader(
        path=PAPERS_DIR,
        glob="**/*.*",
        loader_cls=UnstructuredFileLoader,
        show_progress=True,
        use_multithreading=True,
    )
    splits = split_documents(loader.load())
    vector_db = FAISS.from_documents(documents=splits, embedding=embeddings)
    vector_db.save_local(FAISS_INDEX_DIR)
    return vector_db


def add_files_to_vector_db(file_paths, embeddings, vector_db):
    docs = []
    for path in file_paths:
        docs.extend(UnstructuredFileLoader(path).load())
    splits = split_documents(docs)

    if vector_db is None:
        vector_db = FAISS.from_documents(documents=splits, embedding=embeddings)
    else:
        vector_db.add_documents(splits)

    vector_db.save_local(FAISS_INDEX_DIR)
    return vector_db


def build_rag_chain(llm, retriever):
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
    history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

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
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    return create_retrieval_chain(history_aware_retriever, question_answer_chain)


# ============================================
# Session state
# ============================================
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "messages" not in st.session_state:
    st.session_state.messages = []
if "vector_db" not in st.session_state:
    st.session_state.vector_db = None
    st.session_state.vector_db_loaded = False

embeddings = get_embeddings()
llm = get_llm()

if not st.session_state.vector_db_loaded:
    with st.spinner("Đang tải cơ sở dữ liệu vector..."):
        st.session_state.vector_db = load_or_build_vector_db(embeddings)
        st.session_state.vector_db_loaded = True

# ============================================
# Sidebar: quản lý tài liệu
# ============================================
if "is_admin" not in st.session_state:
    st.session_state.is_admin = False

with st.sidebar:
    st.markdown("### 📁 Tài liệu")

    if not UPLOAD_PASSWORD:
        st.caption("Chatbot trả lời dựa trên tài liệu đã có sẵn.")
    elif not st.session_state.is_admin:
        with st.expander("🔒 Thêm tài liệu (quản trị viên)"):
            pwd = st.text_input("Mật khẩu", type="password", key="upload_pwd")
            if st.button("Mở khóa"):
                if pwd == UPLOAD_PASSWORD:
                    st.session_state.is_admin = True
                    st.rerun()
                else:
                    st.error("Sai mật khẩu.")
    else:
        st.caption("✅ Đã xác thực — bạn có thể thêm tài liệu.")

        uploaded_files = st.file_uploader(
            "Tải lên tài liệu",
            type=["pdf", "txt", "md", "xlsx", "xls"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )

        if uploaded_files and st.button("➕ Thêm vào cơ sở dữ liệu", use_container_width=True, type="primary"):
            os.makedirs(PAPERS_DIR, exist_ok=True)
            saved_paths = []
            for uploaded_file in uploaded_files:
                dest_path = os.path.join(PAPERS_DIR, uploaded_file.name)
                with open(dest_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                saved_paths.append(dest_path)

            with st.spinner(f"Đang xử lý {len(saved_paths)} tệp và cập nhật cơ sở dữ liệu..."):
                try:
                    st.session_state.vector_db = add_files_to_vector_db(
                        saved_paths, embeddings, st.session_state.vector_db
                    )
                    st.success(f"Đã thêm {len(saved_paths)} tệp!")
                    st.rerun()
                except Exception as e:
                    st.error(f"Lỗi khi xử lý tệp: {e}")

        st.divider()

    existing_files = sorted(os.listdir(PAPERS_DIR)) if os.path.isdir(PAPERS_DIR) else []
    st.markdown(f"**Tài liệu hiện có ({len(existing_files)})**")
    if existing_files:
        chips = "".join(f'<span class="doc-chip">📄 {name}</span>' for name in existing_files)
        st.markdown(chips, unsafe_allow_html=True)
    else:
        st.caption("Chưa có tài liệu nào.")

    st.divider()
    if st.button("🗑️ Xóa lịch sử trò chuyện", use_container_width=True):
        st.session_state.chat_history = []
        st.session_state.messages = []
        st.rerun()

# ============================================
# Giao diện chat chính
# ============================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-row">
            <div class="hero-emoji">🎓</div>
            <div>
                <h1>Chatbot Sổ Tay Sinh Viên</h1>
                <p>Hỏi đáp nhanh về học phí, quy chế, thủ tục... dựa trên Sổ tay sinh viên của trường.</p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if st.session_state.vector_db is None:
    st.markdown(
        """
        <div class="empty-state">
            <div class="big-icon">📚</div>
            <h3>Chưa có tài liệu nào</h3>
            <p>Hãy tải lên tài liệu ở thanh bên trái để bắt đầu trò chuyện.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    retriever = st.session_state.vector_db.as_retriever(search_kwargs={"k": 3})
    rag_chain = build_rag_chain(llm, retriever)

    SUGGESTED_QUESTIONS = [
        "Quy định về học phí như thế nào?",
        "Thủ tục xin nghỉ học tạm thời ra sao?",
        "Điều kiện để được xét tốt nghiệp?",
    ]

    if not st.session_state.messages:
        st.info("👋 Xin chào! Hãy đặt câu hỏi về Sổ tay sinh viên bên dưới.")
        st.markdown('<p class="suggest-label">💡 Gợi ý câu hỏi</p>', unsafe_allow_html=True)
        cols = st.columns(len(SUGGESTED_QUESTIONS))
        for col, suggestion in zip(cols, SUGGESTED_QUESTIONS):
            with col:
                if st.button(suggestion, use_container_width=True, key=f"suggest_{suggestion}"):
                    st.session_state.pending_question = suggestion
                    st.rerun()

    for msg in st.session_state.messages:
        avatar = "🧑‍🎓" if msg["role"] == "user" else "🎓"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    question = st.chat_input("Nhập câu hỏi của bạn...")
    if not question and st.session_state.get("pending_question"):
        question = st.session_state.pop("pending_question")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑‍🎓"):
            st.markdown(question)

        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("Đang tra cứu thông tin..."):
                try:
                    response = rag_chain.invoke({
                        "input": question,
                        "chat_history": st.session_state.chat_history,
                    })
                    answer = response["answer"]
                    st.markdown(answer)
                    st.session_state.chat_history.extend([
                        HumanMessage(content=question),
                        AIMessage(content=answer),
                    ])
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    st.error(f"Đã xảy ra sự cố khi kết nối với API: {e}")
