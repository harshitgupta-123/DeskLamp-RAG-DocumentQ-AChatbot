# Basic RAG Project

A minimal, working example of Retrieval-Augmented Generation (RAG) — the technique
behind "chat with your documents" tools.

## How RAG works (in plain terms)

An LLM only knows what it was trained on. RAG lets it answer questions about
*your* documents by doing this at question time:

1. **Chunk** — break your documents into small pieces.
2. **Embed** — turn each piece into a list of numbers (a vector) that captures its meaning.
3. **Store** — save those vectors in a vector database.
4. **Retrieve** — when a question comes in, embed the question too, and find the
   stored chunks whose vectors are most similar (closest in meaning) to it.
5. **Generate** — hand those chunks + the question to an LLM and say "answer using
   only this."

This project has three entry points:

- `ingest.py` — reads the `.txt` **and `.pdf`** files in `data/`, chunks them,
  embeds them, and saves them to a local vector database (`chroma_db/`).
- `ask.py` — command-line chat: retrieves the most relevant chunks and asks
  Claude to answer using only those chunks.
- `app.py` — **the full web app.** Upload PDFs from the browser, chat with
  history (follow-up questions work), and see which document each answer
  came from.

## The stack, and why

| Piece | Tool | Why |
|---|---|---|
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Runs locally on your machine, completely free, no API key needed |
| Vector database | `ChromaDB` | Simple, beginner-friendly, stores data on disk automatically |
| Answer generation | Ollama (`llama3.2`, default) **or** Claude API | Ollama is 100% free and local; Claude is smarter — switch with one line in `llm.py` |

The only thing that costs money is the final "generate an answer" step, and it's
pennies for a project like this.

## Setup

**1. Install Python 3.9+** if you don't have it: https://www.python.org/downloads/

**2. Open a terminal in this project folder** and create a virtual environment
(keeps this project's packages separate from everything else on your computer):

```bash
python3 -m venv venv

# Activate it:
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

**3. Install the dependencies:**

```bash
pip install -r requirements.txt
```

**4. Choose your LLM — free local, or Claude API:**

The project ships with **Ollama** (free, runs on your own machine) as the
default, so you can use it without spending anything:

- Install Ollama from https://ollama.com
- Then in a terminal: `ollama pull llama3.2` (one-time, ~2GB download)

That's it — skip to "Running it". To use **Claude** instead (smarter answers,
needs API credits), open `llm.py` and change one line:

```python
PROVIDER = "claude"   # was "ollama"
```

...then get an API key:
- Go to https://console.anthropic.com and sign up / log in
- Create an API key under "API Keys"
- Set it as an environment variable:

```bash
export ANTHROPIC_API_KEY="your-key-here"     # Mac/Linux
setx ANTHROPIC_API_KEY "your-key-here"        # Windows (open a new terminal after)
```

## Running it

**Web app (recommended):**

```bash
streamlit run app.py
```

Open the URL it prints (usually http://localhost:8501), upload your PDFs in the
sidebar, click **Process documents**, and start chatting. Follow-up questions
like “explain that more simply” work because the app sends recent chat history
to Claude along with each question.

**Command line (the same pipeline, no browser):**

```bash
python ingest.py   # builds the vector database from data/ — run once, or after editing data/
python ask.py      # ask questions interactively
```

Both interfaces share the same vector database, so files ingested one way are
available in the other.

Try asking things like "What's the hottest planet?" or "How much caffeine is in
a cup of coffee?" — the answers come only from the sample files in `data/`, and
`ask.py` prints which file each answer was sourced from.

## Using your own data

Swap out the files in `data/` with your own `.txt` files, then re-run `ingest.py`.
A couple of notes as you grow this:

- **PDFs** are supported natively now (via `pypdf`) — drop them in `data/` or
  upload them in the web app. Scanned/image-only PDFs have no text layer and
  are skipped; they'd need OCR (e.g. `pytesseract`) — a great next extension.
- **Word docs**: convert them to `.txt`/`.pdf` first, or extend
  `load_documents()` with `python-docx`.
- **Bigger document sets**: the character-based chunking here is intentionally
  simple. For longer or more structured documents, chunking by paragraph or
  sentence (e.g. with `langchain`'s text splitters) usually retrieves better.
- **Better retrieval**: `TOP_K = 3` in `ask.py` controls how many chunks get
  retrieved per question — raise it if answers seem to be missing context, lower
  it if answers seem to wander.

## A note on cost

`ingest.py` never calls the Claude API — embedding is free and local. Only
`ask.py` uses the API, and only for the final answer. `claude-haiku-4-5-20251001`
is Anthropic's cheapest current model, so even hundreds of questions on a small
knowledge base like this should cost well under a dollar. Check
https://console.anthropic.com for your current usage and any free credits on
your account.
