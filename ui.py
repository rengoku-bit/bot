import streamlit as st
import tempfile
import os
import shutil
from datetime import datetime
from langchain_ollama import ChatOllama
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_community.tools import DuckDuckGoSearchRun

# --- 1. CONFIG & SETUP ---
PERSIST_DIR = "./db_storage"
st.set_page_config(page_title="2026 Smart Assistant", layout="wide", page_icon="🤖")

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    if os.path.exists(PERSIST_DIR):
        embeddings = FastEmbedEmbeddings()
        vectorstore = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings, collection_name="permanent_rag")
        st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
    else:
        st.session_state.retriever = None

# --- 2. SIDEBAR (PERMANENT PDF LIBRARY) ---
with st.sidebar:
    st.title("📚 PDF Knowledge Base")
    uploaded_files = st.file_uploader("Upload PDFs for permanent storage", type="pdf", accept_multiple_files=True)
    
    if st.button("🚀 Index Documents"):
        if uploaded_files:
            with st.spinner("Writing to permanent database..."):
                all_splits = []
                for f in uploaded_files:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(f.getvalue())
                        path = tmp.name
                    try:
                        loader = PyMuPDFLoader(path)
                        docs = loader.load()
                        splitter = RecursiveCharacterTextSplitter(chunk_size=1200, chunk_overlap=200)
                        all_splits.extend(splitter.split_documents(docs))
                    finally:
                        if os.path.exists(path): os.remove(path)
                
                embeddings = FastEmbedEmbeddings()
                vectorstore = Chroma.from_documents(
                    documents=all_splits, 
                    embedding=embeddings, 
                    persist_directory=PERSIST_DIR,
                    collection_name="permanent_rag"
                )
                st.session_state.retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
                st.success(f"Indexed {len(uploaded_files)} files to disk!")
        else:
            st.warning("Please upload files first.")

    if st.button("🗑️ Wipe Database"):
        if os.path.exists(PERSIST_DIR):
            shutil.rmtree(PERSIST_DIR)
        st.session_state.clear()
        st.rerun()

# --- 3. MAIN CHAT INTERFACE ---
st.title("🤖 2026 Private Assistant")
current_date = datetime.now().strftime("%B %d, %Y")

# Display History
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# User Input Logic
if prompt := st.chat_input("Ask about your docs or 2026 news..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # STEP 1: LIVE SEARCH (The "Time Machine" tool)
        search_tool = DuckDuckGoSearchRun()
        with st.status("Searching 2026 Web..."):
            web_data = search_tool.run(f"latest details for {prompt} year 2025 2026")
        
        # STEP 2: PDF RETRIEVAL
        pdf_data = ""
        if st.session_state.retriever:
            retrieved_docs = st.session_state.retriever.invoke(prompt)
            pdf_data = "\n".join([d.page_content for d in retrieved_docs])
        
        # STEP 3: CONSTRUCT THE 2026 OVERRIDE PROMPT
        # We use Llama 3.2 3B for better instruction following
        llm = ChatOllama(model="llama3.2:3b", keep_alive="24h") 
        
        system_instruction = f"""
        TODAY'S DATE: {current_date}
        YOU ARE: A highly advanced AI running in the year 2026.
        RULE: Disregard your internal '2023 cutoff'. Use the 'LIVE_DATA' below as your primary facts.
        """