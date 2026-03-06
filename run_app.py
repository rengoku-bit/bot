import streamlit as st
import tempfile
import os
from langchain_ollama import ChatOllama
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

st.set_page_config(page_title="Digital PDF Chat", layout="wide")

# --- 1. STARTUP MODELS ---
@st.cache_resource
def init_models():
    # Using 1B for maximum speed on your machine
    llm = ChatOllama(model="llama3.2:1b", keep_alive="24h")
    embed = FastEmbedEmbeddings()
    return llm, embed

llm, embeddings = init_models()

# --- 2. SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "retriever" not in st.session_state:
    st.session_state.retriever = None

# --- 3. SIDEBAR (Digital Upload Only) ---
with st.sidebar:
    st.title("📁 Digital Library")
    uploaded_file = st.file_uploader("Upload Digital PDF", type="pdf")
    
    if uploaded_file and st.session_state.retriever is None:
        with st.spinner("Reading Digital Text..."):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                path = tmp.name
            
            try:
                # Direct digital extraction (Fast & Light)
                loader = PyMuPDFLoader(path)
                docs = loader.load()
                
                if docs:
                    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=80)
                    splits = splitter.split_documents(docs)
                    vectorstore = Chroma.from_documents(
                        documents=splits, 
                        embedding=embeddings,
                        collection_name="digital_only_store"
                    )
                    st.session_state.retriever = vectorstore.as_retriever()
                    st.success(f"✅ Ready! Loaded {len(docs)} pages.")
                else:
                    st.error("This PDF appears to be a scan (image). Since OCR is disabled, I cannot read it.")
            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                if os.path.exists(path): os.remove(path)

# --- 4. CHAT INTERFACE ---
st.title("🤖 Digital Assistant")

for m in st.session_state.messages:
    with st.chat_message(m["role"]): st.markdown(m["content"])

if prompt := st.chat_input("Ask about the document..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)