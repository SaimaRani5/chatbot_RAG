import os
import streamlit as st
from langchain_community.document_loaders import (
    PyPDFLoader, Docx2txtLoader, UnstructuredMarkdownLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_together import TogetherEmbeddings
from langchain_community.llms import Together
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
import hashlib
import json
import pandas as pd
from langchain_core.documents import Document  

# --- CONFIG ---
DATA_LAKE = "data_lake"
CHROMA_PATH = "chroma_db"
HASH_FILE = "file_hashes.json"

os.makedirs(DATA_LAKE, exist_ok=True)

# --- LOAD API KEY ---
load_dotenv()
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")
assert TOGETHER_API_KEY, "Set TOGETHER_API_KEY in .env!"

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("🤖 Chat with your Data Lake (PDF, Word, CSV, etc)")

# --- File hash utilities ---
def hash_file(filepath):
    """Returns a hash of a file for change detection."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def load_hashes():
    if os.path.exists(HASH_FILE):
        with open(HASH_FILE, "r") as f:
            return json.load(f)
    return {}

def save_hashes(hashes):
    with open(HASH_FILE, "w") as f:
        json.dump(hashes, f, indent=2)

# --- Data loading: Support many file types ---
def load_all_documents(folder, prev_hashes):
    docs = []
    new_hashes = {}
    changed = False
    for filename in os.listdir(folder):
        path = os.path.join(folder, filename)
        if not os.path.isfile(path):
            continue
        ext = filename.lower().split(".")[-1]
        file_h = hash_file(path)
        new_hashes[filename] = file_h
        if filename not in prev_hashes or prev_hashes[filename] != file_h:
            try:
                if ext == "pdf":
                    docs.extend(PyPDFLoader(path).load())
                elif ext == "docx":
                    docs.extend(Docx2txtLoader(path).load())
                elif ext == "md":
                    docs.extend(UnstructuredMarkdownLoader(path).load())
                elif ext == "csv":
                    df = pd.read_csv(path)
                    for idx, row in df.iterrows():
                        docs.append({"page_content": row.to_string(), "metadata": {"source": path}})
                elif ext == "txt":
                    with open(path, "r", encoding="utf-8") as f:
                        docs.append(Document(page_content=f.read(), metadata={"source": path}))
                else:
                    continue
                changed = True
            except Exception as e:
                st.warning(f"Could not read {filename}: {e}")
    
    docs2 = []
    for d in docs:
        if isinstance(d, Document):
            docs2.append(d)
        elif isinstance(d, dict) and "page_content" in d:
            docs2.append(Document(page_content=d["page_content"], metadata=d.get("metadata", {})))
        else:
            docs2.append(Document(page_content=str(d), metadata={}))
    return docs2, new_hashes, changed


# --- Sidebar: File upload ---
st.sidebar.header("🗃️ Data Lake Controls")
uploaded = st.sidebar.file_uploader("Upload files", type=["pdf", "docx", "md", "csv", "txt"], accept_multiple_files=True)
if uploaded:
    for file in uploaded:
        filepath = os.path.join(DATA_LAKE, file.name)
        with open(filepath, "wb") as f:
            f.write(file.getbuffer())
    st.sidebar.success("Uploaded! Click 'Refresh Data Lake Index' below.")

# --- Sidebar: Manual refresh ---
if st.sidebar.button("🔄 Refresh Data Lake Index"):
    st.cache_resource.clear()
    st.rerun()

# --- Load/build vector DB (caches unless refresh) ---
@st.cache_resource(show_spinner="Indexing documents...")
def get_or_build_db():
    prev_hashes = load_hashes()
    docs, new_hashes, changed = load_all_documents(DATA_LAKE, prev_hashes)
    # If no changes and Chroma exists, just load DB
    if not changed and os.path.exists(CHROMA_PATH):
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=TogetherEmbeddings(
            model="intfloat/multilingual-e5-large-instruct", api_key=TOGETHER_API_KEY))
        return db
    # Otherwise, rebuild vector DB from scratch (only changed files)
    if docs:
        st.info(f"Indexing {len(docs)} new/updated docs...")
        splitter = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)
        chunks = splitter.split_documents(docs)
        embeddings = TogetherEmbeddings(model="intfloat/multilingual-e5-large-instruct", api_key=TOGETHER_API_KEY)
        db = Chroma.from_documents(chunks, embedding=embeddings, persist_directory=CHROMA_PATH)
        db.persist()
        save_hashes(new_hashes)
        return db
    # No new docs: just load existing
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=TogetherEmbeddings(
        model="intfloat/multilingual-e5-large-instruct", api_key=TOGETHER_API_KEY))
    return db

db = get_or_build_db()

# --- Chat history: multi-chat support like ChatGPT ---
if "all_chats" not in st.session_state:
    st.session_state.all_chats = {"Chat 1": []}
if "active_chat" not in st.session_state:
    st.session_state.active_chat = "Chat 1"
if "menu_open_for" not in st.session_state:
    st.session_state.menu_open_for = None  # Which chat's menu is open

# --- Sidebar: Chat controls (like ChatGPT) ---
st.sidebar.header("💬 Chats")
if st.sidebar.button("➕ New Chat"):
    new_chat_name = f"Chat {len(st.session_state.all_chats) + 1}"
    st.session_state.all_chats[new_chat_name] = []
    st.session_state.active_chat = new_chat_name

for chat_name in list(st.session_state.all_chats.keys()):
    cols = st.sidebar.columns([0.7, 0.2])
    if cols[0].button(f"{chat_name}", key=f"select_{chat_name}"):
        st.session_state.active_chat = chat_name
        st.session_state.menu_open_for = None
    if cols[1].button("⋯", key=f"menu_{chat_name}"):
        if st.session_state.menu_open_for == chat_name:
            st.session_state.menu_open_for = None
        else:
            st.session_state.menu_open_for = chat_name
    if st.session_state.menu_open_for == chat_name:
        new_name = st.sidebar.text_input(f"Rename '{chat_name}' to:", value=chat_name, key=f"rename_input_{chat_name}")
        if st.sidebar.button("✏️ Rename", key=f"rename_btn_{chat_name}"):
            if new_name and new_name not in st.session_state.all_chats:
                st.session_state.all_chats[new_name] = st.session_state.all_chats.pop(chat_name)
                if st.session_state.active_chat == chat_name:
                    st.session_state.active_chat = new_name
                st.session_state.menu_open_for = None
        if st.sidebar.button("🗑️ Delete", key=f"delete_btn_{chat_name}"):
            if len(st.session_state.all_chats) > 1:
                st.session_state.all_chats.pop(chat_name)
                if st.session_state.active_chat == chat_name:
                    st.session_state.active_chat = list(st.session_state.all_chats.keys())[0]
                st.session_state.menu_open_for = None
            else:
                st.sidebar.warning("You must have at least one chat.")
    st.sidebar.markdown("---")

st.sidebar.success(f"Active: {st.session_state.active_chat}")

# --- MAIN CHAT UI ---
current_history = st.session_state.all_chats[st.session_state.active_chat]
for role, msg in current_history:
    with st.chat_message("user" if role == "User" else "assistant"):
        st.markdown(msg)

user_question = st.chat_input("Type your message and press Enter...")

if user_question:
    current_history.append(("User", user_question))
    with st.chat_message("user"):
        st.markdown(user_question)
    retriever = db.as_retriever(search_kwargs={"k": 4})
    relevant_docs = retriever.get_relevant_documents(user_question)
    context = "\n\n".join(doc.page_content for doc in relevant_docs)
    prompt = f"""You are an AI assistant for company documents. Use ONLY the context below to answer.
Context:
{context}

Question: {user_question}
Answer:"""
    llm = Together(
        together_api_key=TOGETHER_API_KEY,
        model="meta-llama/Llama-3-70b-chat-hf",
        max_tokens=512,
        temperature=0.1,
    )
    with st.chat_message("assistant"):
        with st.spinner("AI is thinking..."):
            response = llm.invoke(prompt)
            st.markdown(response)
    current_history.append(("AI", response))

