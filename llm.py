"""
The one place where the app talks to an LLM.

Both ask.py (terminal) and app.py (web) call generate() from here, so
switching providers is a one-line change for the whole project:

    PROVIDER = "ollama"   -> free, runs locally via Ollama (default)
    PROVIDER = "claude"   -> Claude API (needs ANTHROPIC_API_KEY + credits)

Ollama setup (one time):
    1. Install from https://ollama.com
    2. In a terminal:  ollama pull llama3.2
    (Ollama runs in the background after install; if generate() can't
     connect, start it by running:  ollama serve)
"""

PROVIDER = "ollama"        # "ollama" or "claude"

OLLAMA_MODEL = "llama3.2"
OLLAMA_URL = "http://localhost:11434/api/chat"

CLAUDE_MODEL = "claude-haiku-4-5-20251001"


class LLMError(Exception):
    """Raised with a human-readable message when generation fails."""


def generate(system_prompt: str, messages: list[dict], max_tokens: int = 800) -> str:
    """Send a system prompt + chat messages to the configured LLM.

    messages = [{"role": "user"/"assistant", "content": "..."}, ...]
    """
    if PROVIDER == "ollama":
        return _generate_ollama(system_prompt, messages)
    elif PROVIDER == "claude":
        return _generate_claude(system_prompt, messages, max_tokens)
    raise LLMError(f"Unknown PROVIDER {PROVIDER!r} in llm.py - use 'ollama' or 'claude'.")


def _generate_ollama(system_prompt: str, messages: list[dict]) -> str:
    import requests

    # Ollama takes the system prompt as just another message at the front
    payload = {
        "model": OLLAMA_MODEL,
        "messages": [{"role": "system", "content": system_prompt}] + messages,
        "stream": False,
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=300)
    except requests.exceptions.ConnectionError:
        raise LLMError(
            "Can't reach Ollama at localhost:11434. Is it running?\n"
            "  - Install it from https://ollama.com if you haven't\n"
            "  - Start it with:  ollama serve\n"
            f"  - Make sure the model is downloaded:  ollama pull {OLLAMA_MODEL}"
        )
    if resp.status_code == 404:
        raise LLMError(
            f"Ollama doesn't have the model '{OLLAMA_MODEL}' yet.\n"
            f"Download it with:  ollama pull {OLLAMA_MODEL}"
        )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def _generate_claude(system_prompt: str, messages: list[dict], max_tokens: int) -> str:
    import os
    import anthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise LLMError(
            "ANTHROPIC_API_KEY is not set. In PowerShell:\n"
            '  $env:ANTHROPIC_API_KEY = "your-key-here"'
        )
    client = anthropic.Anthropic()
    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=max_tokens,
            system=system_prompt,
            messages=messages,
        )
    except anthropic.APIError as e:
        raise LLMError(f"Claude API error: {e}")
    return response.content[0].text


def build_system_prompt(chunks: list[str], mode: str = "teacher") -> str:
    """The RAG instruction. Two modes:

    "strict"  - answer ONLY from the document. Zero hallucination risk, but
                the model can't add its own examples or explanations.
    "teacher" - the document is the source of truth for facts, but the model
                may explain them in its own words with examples and analogies.
                More helpful for learning; small risk of the model adding
                things beyond the document.
    """
    context = "\n\n---\n\n".join(chunks)

    if mode == "strict":
        return f"""You are a helpful assistant answering questions about the user's documents.
Answer using ONLY the context below. You may expand obvious abbreviations in the
user's question (e.g. "BDA" = "Big Data Analytics") to match the context, but the
facts in your answer must come only from the context. If the context doesn't
contain the answer, say you don't know - don't make anything up.

Context:
{context}"""

    return f"""You are a friendly teacher helping a student understand their study material.

The context below (from the student's documents) is your source of truth for
what to cover. Explain those concepts clearly in your own words - use simple
language, real-world examples, and analogies to make them easy to understand,
even if those examples aren't in the context.

Rules:
- Base the core facts and definitions on the context.
- If the question is about something not covered in the context at all, say so
  honestly instead of answering from general knowledge.
- You may expand obvious abbreviations (e.g. "BDA" = "Big Data Analytics").

Context:
{context}"""