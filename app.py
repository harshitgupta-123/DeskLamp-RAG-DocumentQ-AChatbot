"""
The full "Chat with your PDF" web app - a Streamlit UI on top of the same
RAG pipeline used by ingest.py and ask.py.

Run:
    streamlit run app.py

Then open the URL it prints (usually http://localhost:8501).

What it adds over the command-line scripts:
- Upload PDFs / .txt files from the browser (no need to copy into data/)
- A chat interface with history, so follow-up questions work
- Shows which document each answer came from
"""

import os
import tempfile

import streamlit as st
import chromadb
from chromadb.utils import embedding_functions

import llm

# Reuse the exact same chunking + PDF reading logic as the CLI scripts,
# so the web app and the terminal scripts always behave the same way.
from ingest import chunk_text, read_pdf, CHUNK_SIZE, CHUNK_OVERLAP, DB_DIR

TOP_K = 3
COLLECTION_NAME = "documents"


# ---------------------------------------------------------------------------
# Cached resources - loaded once, reused across every interaction.
# Without @st.cache_resource, Streamlit would reload the ~80MB embedding
# model on every single click, which would make the app painfully slow.
# ---------------------------------------------------------------------------

@st.cache_resource
def get_embed_fn():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


@st.cache_resource
def get_chroma_client():
    return chromadb.PersistentClient(path=DB_DIR)


def get_collection():
    """Get the collection if it exists (e.g. created by ingest.py or an upload)."""
    client = get_chroma_client()
    try:
        return client.get_collection(COLLECTION_NAME, embedding_function=get_embed_fn())
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Ingestion (browser uploads -> vector database)
# ---------------------------------------------------------------------------

def ingest_uploaded_files(uploaded_files) -> int:
    """Chunk + embed the uploaded files and store them in ChromaDB.

    Returns the number of chunks stored. Replaces the whole collection so
    the app always reflects exactly the files you last processed.
    """
    docs = []
    for uf in uploaded_files:
        name = uf.name
        if name.lower().endswith(".pdf"):
            # pypdf needs a real file path, so write the upload to a temp file
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uf.getvalue())
                tmp_path = tmp.name
            try:
                text = read_pdf(tmp_path)
            finally:
                os.unlink(tmp_path)
        else:  # .txt
            text = uf.getvalue().decode("utf-8", errors="replace")

        if text.strip():
            docs.append({"filename": name, "text": text})
        else:
            st.warning(f"Skipped {name}: couldn't read any text, even with OCR.")

    if not docs:
        return 0

    all_chunks, metadatas, ids = [], [], []
    chunk_id = 0
    for doc in docs:
        for chunk in chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP):
            all_chunks.append(chunk)
            metadatas.append({"source": doc["filename"]})
            ids.append(f"chunk_{chunk_id}")
            chunk_id += 1

    client = get_chroma_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME, embedding_function=get_embed_fn())
    collection.add(documents=all_chunks, metadatas=metadatas, ids=ids)
    return len(all_chunks)


# ---------------------------------------------------------------------------
# Retrieval + generation
# ---------------------------------------------------------------------------

def retrieve(collection, question: str, k: int = TOP_K):
    results = collection.query(query_texts=[question], n_results=k)
    return results["documents"][0], results["metadatas"][0]


def generate_answer(question: str, chunks: list[str], history: list[dict], mode: str) -> str:
    """Ask the LLM (Ollama or Claude - see llm.py), giving it the retrieved
    chunks AND the chat so far.

    Passing the history is what makes follow-up questions like
    "explain that more simply" work - the model can see what "that" refers to.
    """
    system_prompt = llm.build_system_prompt(chunks, mode=mode)
    # We send the last few turns so the conversation has memory
    # without the prompt growing forever.
    messages = history[-6:] + [{"role": "user", "content": question}]
    return llm.generate(system_prompt, messages)


# ---------------------------------------------------------------------------
# The UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="DeskLamp — chat with your notes", page_icon="🔆")

# ---------------------------------------------------------------------------
# Look & feel: "late-night study session".
# Deep indigo desk + a warm lamp glow at the top. Answers sit on paper-like
# cards; sources look like highlighter tags. Fonts: Space Grotesk (display),
# Inter (body), JetBrains Mono (chunks/sources).
# The color theme itself lives in .streamlit/config.toml.
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stApp { font-family: 'Inter', sans-serif; }

/* The lamp: a warm glow falling from the top of the desk */
.stApp::before {
  content: "";
  position: fixed; inset: 0;
  pointer-events: none;
  background: radial-gradient(60% 34% at 50% -6%, rgba(255,180,84,0.16), rgba(255,180,84,0.05) 45%, transparent 70%);
  z-index: 0;
}

/* Hero */
.dl-hero { margin: 0 0 1.4rem 0; }
.dl-eyebrow {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem; letter-spacing: 0.18em; text-transform: uppercase;
  color: #FFB454; margin-bottom: 0.35rem;
}
.dl-title {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 2.1rem; font-weight: 700; line-height: 1.15;
  color: #E9E7E0; margin: 0;
}
.dl-sub { color: #9AA0B5; font-size: 0.95rem; margin-top: 0.45rem; }

/* Chat cards */
[data-testid="stChatMessage"] {
  background: #1B1F2E;
  border: 1px solid #262B3D;
  border-radius: 14px;
  padding: 1rem 1.1rem;
  margin-bottom: 0.35rem;
}
[data-testid="stChatMessage"] p { line-height: 1.65; }

/* Chat input: keep it anchored and lamp-lit */
[data-testid="stChatInput"] textarea { font-family: 'Inter', sans-serif; }
[data-testid="stChatInput"] { border-color: #262B3D; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #151827;
  border-right: 1px solid #232838;
}
[data-testid="stSidebar"] h2 {
  font-family: 'Space Grotesk', sans-serif;
  font-size: 1.0rem; color: #E9E7E0;
}

/* Source tags: little highlighter chips */
.dl-sources { margin-top: 0.55rem; }
.dl-chip {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #FFB454;
  background: rgba(255,180,84,0.10);
  border: 1px solid rgba(255,180,84,0.35);
  border-radius: 999px;
  padding: 0.14rem 0.6rem;
  margin: 0 0.35rem 0.25rem 0;
}
.dl-chip-label {
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.68rem; letter-spacing: 0.14em; text-transform: uppercase;
  color: #6E7590; margin-right: 0.45rem;
}

/* Retrieved chunks read like source material: mono, quiet */
[data-testid="stExpander"] {
  border: 1px solid #232838; border-radius: 12px; background: #171A28;
}
[data-testid="stExpander"] pre, [data-testid="stExpander"] code {
  font-family: 'JetBrains Mono', monospace; font-size: 0.78rem;
}

/* Empty state */
.dl-empty {
  border: 1px dashed #2E3450; border-radius: 16px;
  background: #171A28;
  padding: 2rem 1.6rem; text-align: center; color: #9AA0B5;
  margin-top: 1.2rem;
}
.dl-empty b { color: #E9E7E0; }

/* Respect users who prefer less motion */
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="dl-hero">
  <div class="dl-eyebrow">late-night study mode</div>
  <p class="dl-title">🔆 DeskLamp</p>
  <div class="dl-sub">Apne notes upload karo, unse baat karo — har answer ke saath source bhi.</div>
</div>
""", unsafe_allow_html=True)

# --- Sidebar: upload & process files ---
with st.sidebar:
    st.header("1. Add documents")
    uploaded = st.file_uploader(
        "Upload PDF or .txt files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
    )
    if st.button("Process documents", disabled=not uploaded):
        with st.spinner("Chunking and embedding... (scanned PDFs get OCR'd - can take ~10-20s per page)"):
            n = ingest_uploaded_files(uploaded)
        if n:
            st.success(f"Stored {n} chunks. Ask away!")
            st.session_state.messages = []  # fresh docs -> fresh conversation

    st.divider()
    st.header("2. Answer style")
    mode = st.radio(
        "How should answers work?",
        options=["teacher", "strict"],
        format_func=lambda m: (
            "🧑‍🏫 Teacher - explains with examples"
            if m == "teacher"
            else "📄 Strict - only what's in the document"
        ),
        help="Teacher mode uses your document as the source but explains "
             "concepts with its own examples and analogies. Strict mode "
             "answers only from the document text - zero chance of the "
             "model adding anything, but drier answers.",
    )

    st.divider()
    st.caption(
        "Tip: you can also put files in `data/` and run `python ingest.py` - "
        "this app reads the same database."
    )
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# --- Guard rail: database must exist ---
collection = get_collection()
if collection is None or collection.count() == 0:
    st.markdown(
        '''<div class="dl-empty">🗂️<br><b>Desk khali hai.</b><br>
        Sidebar mein PDF ya .txt upload karo, phir <b>Process documents</b> dabao.</div>''',
        unsafe_allow_html=True,
    )
    st.stop()

# --- Chat history ---
if "messages" not in st.session_state:
    st.session_state.messages = []



def render_sources(sources: str):
    chips = "".join(f'<span class="dl-chip">{s.strip()}</span>' for s in sources.split(","))
    st.markdown(f'<div class="dl-sources"><span class="dl-chip-label">Sources</span>{chips}</div>',
                unsafe_allow_html=True)

AVATARS = {"user": "🧑\u200d🎓", "assistant": "📖"}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar=AVATARS[msg["role"]]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            render_sources(msg["sources"])

# --- Handle a new question ---
if question := st.chat_input("Ask something about your documents..."):
    # Save the question FIRST, so it stays in the chat even if generation fails
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)

    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        with st.spinner("Thinking... (local model - can take 30-60s on CPU)"):
            chunks, metadatas = retrieve(collection, question)
            # history for the API = plain role/content pairs, excluding the
            # question we just appended (it's passed separately)
            api_history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ]
            try:
                answer = generate_answer(question, chunks, api_history, mode)
                failed = False
            except llm.LLMError as e:
                answer = f"⚠️ {e}"
                failed = True
        if failed:
            st.error(answer)
            sources = ""
        else:
            sources = ", ".join(sorted({m["source"] for m in metadatas}))
            st.markdown(answer)
            render_sources(sources)
            with st.expander("🔍 Show retrieved chunks (debug)"):
                for i, (chunk, meta) in enumerate(zip(chunks, metadatas), 1):
                    st.markdown(f"**Chunk {i}** — from `{meta['source']}`")
                    st.text(chunk)

    # Save the assistant turn (answer or error) so it survives the rerun
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )