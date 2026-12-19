"""
rag_app.py - Chat with your PDFs (Streamlit + LangChain + OpenAI + FAISS)

Install:
    pip install streamlit langchain langchain-openai langchain-community \
        langchain-text-splitters pypdf faiss-cpu

Run:
    streamlit run rag_app.py
"""

import os
import tempfile

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Use FAISS if it is installed, otherwise fall back to an in-memory store
# (handy on Python versions that have no faiss-cpu wheel yet).
try:
    import faiss  # noqa: F401
    from langchain_community.vectorstores import FAISS

    USING_FAISS = True
except ImportError:
    from langchain_core.vectorstores import InMemoryVectorStore

    USING_FAISS = False

CHAT_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"

PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant that answers questions using only the "
            "context below. If the answer is not in the context, say you could "
            "not find it in the documents.\n\nContext:\n{context}",
        ),
        ("human", "{question}"),
    ]
)


# ----------------------------- helpers ---------------------------------------
def load_pdfs(uploaded_files):
    """Read uploaded PDFs into a list of LangChain Documents (one per page)."""
    documents = []
    for uploaded in uploaded_files:
        # Windows can't reopen an open temp file, so close it before loading.
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded.getvalue())
            tmp_path = tmp.name
        try:
            pages = PyPDFLoader(tmp_path).load()
            for page in pages:
                page.metadata["source"] = uploaded.name
            documents.extend(pages)
        finally:
            os.remove(tmp_path)
    return documents


def build_vectorstore(uploaded_files, api_key, chunk_size, chunk_overlap):
    """Load, split, embed and index the PDFs. Returns (vectorstore, n_chunks)."""
    documents = load_pdfs(uploaded_files)
    if not documents:
        raise ValueError("No text could be extracted from the uploaded PDFs.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = splitter.split_documents(documents)
    if not chunks:
        raise ValueError("No text chunks were produced (are the PDFs scanned images?).")

    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL, api_key=api_key)
    if USING_FAISS:
        store = FAISS.from_documents(chunks, embeddings)
    else:
        store = InMemoryVectorStore.from_documents(chunks, embeddings)
    return store, len(chunks)


def answer_question(question, vectorstore, api_key, k):
    """Retrieve the top-k chunks and ask the LLM. Returns (answer, source_docs)."""
    docs = vectorstore.as_retriever(search_kwargs={"k": k}).invoke(question)
    context = "\n\n".join(doc.page_content for doc in docs)

    llm = ChatOpenAI(model=CHAT_MODEL, api_key=api_key, temperature=0)
    chain = PROMPT | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})
    return answer, docs


def render_sources(docs):
    with st.expander("Sources"):
        for doc in docs:
            name = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            label = f"{name}, page {page + 1}" if isinstance(page, int) else name
            st.markdown(f"**{label}**")
            snippet = doc.page_content.strip()
            st.caption(snippet[:400] + ("..." if len(snippet) > 400 else ""))


# ------------------------------- UI ------------------------------------------
st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")
st.title("📄 Chat with your PDFs")

if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Setup")
    api_key = st.text_input(
        "OpenAI API key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
    )
    files = st.file_uploader("Upload PDF(s)", type="pdf", accept_multiple_files=True)

    with st.expander("Advanced settings"):
        chunk_size = st.slider("Chunk size", 300, 2000, 1000, step=100)
        chunk_overlap = st.slider("Chunk overlap", 0, 500, 150, step=50)
        top_k = st.slider("Chunks retrieved per question", 1, 10, 4)

    if st.button("Process documents", type="primary", use_container_width=True):
        if not api_key:
            st.error("Enter your OpenAI API key first.")
        elif not files:
            st.error("Upload at least one PDF.")
        else:
            try:
                with st.spinner("Reading and indexing your PDFs..."):
                    store, n_chunks = build_vectorstore(
                        files, api_key, chunk_size, chunk_overlap
                    )
                st.session_state.vectorstore = store
                st.session_state.messages = []
                st.success(f"Indexed {len(files)} file(s) into {n_chunks} chunks.")
            except Exception as exc:
                st.error(f"Could not process documents: {exc}")

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.caption(
        "Vector store: " + ("FAISS" if USING_FAISS else "in-memory (FAISS not installed)")
    )

# Replay chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            render_sources(message["sources"])

# New question
if question := st.chat_input("Ask a question about your documents"):
    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("assistant"):
        if st.session_state.vectorstore is None:
            reply, sources = "Please upload and process your PDFs first (see the sidebar).", []
            st.markdown(reply)
        elif not api_key:
            reply, sources = "Please enter your OpenAI API key in the sidebar.", []
            st.markdown(reply)
        else:
            try:
                with st.spinner("Thinking..."):
                    reply, sources = answer_question(
                        question, st.session_state.vectorstore, api_key, top_k
                    )
                st.markdown(reply)
                render_sources(sources)
            except Exception as exc:
                reply, sources = f"Something went wrong: {exc}", []
                st.error(reply)

    st.session_state.messages.append(
        {"role": "assistant", "content": reply, "sources": sources}
    )