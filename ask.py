"""
Step 2 of the RAG pipeline: ask questions and get answers grounded in the
documents you ingested. Works with Ollama (free, local) or Claude - see llm.py.

Run after ingest.py:
    python ask.py
"""

import chromadb
from chromadb.utils import embedding_functions

import llm

DB_DIR = "chroma_db"
TOP_K = 3   # how many chunks to retrieve per question


def get_collection():
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=DB_DIR)
    return client.get_collection("documents", embedding_function=embed_fn)


def retrieve(collection, question: str, k: int = TOP_K):
    """Return the k chunks whose meaning is closest to the question."""
    results = collection.query(query_texts=[question], n_results=k)
    return results["documents"][0], results["metadatas"][0]


def main():
    try:
        collection = get_collection()
    except Exception:
        print("No vector database found. Run 'python ingest.py' first.")
        return

    print(f"RAG assistant ready (provider: {llm.PROVIDER}). "
          "Ask a question (or type 'quit' to exit).\n")

    history = []  # chat memory, so follow-up questions work

    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        chunks, metadatas = retrieve(collection, question)
        system_prompt = llm.build_system_prompt(chunks)
        messages = history[-6:] + [{"role": "user", "content": question}]

        try:
            answer = llm.generate(system_prompt, messages)
        except llm.LLMError as e:
            print(f"\n[!] {e}\n")
            continue

        sources = ", ".join(sorted({m["source"] for m in metadatas}))
        print(f"\nAssistant: {answer}")
        print(f"(sources: {sources})\n")

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
