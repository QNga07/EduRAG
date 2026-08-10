# Copyright (c) 2026 QNga07
# Licensed under the MIT License. See LICENSE file in the project root.
import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")

EMBEDDING_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Đổi sang mô hình chuẩn chat hỗ trợ tiếng Việt cực tốt
LLM_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct" 
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "regulations"

def get_rag_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    vectorstore = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME,
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    template = """Bạn là trợ lý ảo thông minh của trường ĐH CNTT&TT. 
Dựa vào ngữ cảnh sau để trả lời câu hỏi bằng tiếng Việt:
{context}

Câu hỏi: {question}

Trả lời:"""
    prompt = ChatPromptTemplate.from_template(template)

    llm_endpoint = HuggingFaceEndpoint(
        repo_id=LLM_MODEL_ID,
        temperature=0.1,
        max_new_tokens=512,
        huggingfacehub_api_token=hf_token
    )

    llm = ChatHuggingFace(llm=llm_endpoint)

    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return rag_chain

if __name__ == "__main__":
    chain = get_rag_chain()
    query = "điều kiện xét học bổng hoặc cảnh báo học vụ là gì?"
    print(f"Câu hỏi: {query}\n")
    response = chain.invoke(query)
    print("--- Trả lời từ AI ---")
    print(response)