"""
Step 1 of the RAG pipeline: turn the .txt and .pdf files in data/ into a
searchable vector database.

Run this once, and again any time you add or change files in data/:
    python ingest.py
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

DATA_DIR = "data"
DB_DIR = "chroma_db"
CHUNK_SIZE = 500     # characters per chunk
CHUNK_OVERLAP = 50   # characters shared between consecutive chunks, so we
                      # don't cut a sentence's meaning cleanly in half


def read_pdf(path: str) -> str:
    """Extract all text from a PDF, page by page.

    Tries the fast way first (reading the PDF's text layer). If the PDF turns
    out to be scanned - i.e. it's just photos of pages with no text layer -
    falls back to OCR: render each page as an image and "read" the pixels.
    """
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    text = "\n".join(pages)
    if text.strip():
        return text
    # No text layer -> scanned PDF -> OCR
    print("  No text layer found - running OCR (this can take a while)...")
    return ocr_pdf(path)


_ocr_engine = None  # created once, reused for every page/file


def ocr_pdf(path: str) -> str:
    """OCR a scanned PDF: render each page to an image, then read the text.

    Uses pypdfium2 (page -> image) + RapidOCR (image -> text). Both are
    plain pip installs - no extra software needed on Windows.
    """
    global _ocr_engine
    import numpy as np
    import pypdfium2 as pdfium
    from rapidocr_onnxruntime import RapidOCR

    if _ocr_engine is None:
        _ocr_engine = RapidOCR()

    pdf = pdfium.PdfDocument(path)
    page_texts = []
    for i, page in enumerate(pdf):
        # scale=2.0 renders at ~144 DPI - higher = sharper but slower
        img = page.render(scale=2.0).to_pil()
        result, _ = _ocr_engine(np.array(img))
        page_text = "\n".join(item[1] for item in result) if result else ""
        page_texts.append(page_text)
        print(f"    OCR page {i + 1}/{len(pdf)} done")
    return "\n".join(page_texts)


def load_documents(data_dir: str) -> list[dict]:
    """Read every .txt and .pdf file in data_dir into memory."""
    docs = []
    for filename in sorted(os.listdir(data_dir)):
        path = os.path.join(data_dir, filename)
        if filename.lower().endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                docs.append({"filename": filename, "text": f.read()})
        elif filename.lower().endswith(".pdf"):
            text = read_pdf(path)
            if text.strip():
                docs.append({"filename": filename, "text": text})
            else:
                print(f"  Skipping {filename}: no extractable text "
                      "(it might be a scanned/image-only PDF).")
    return docs


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split one document into overlapping character chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def main():
    print(f"Loading documents from {DATA_DIR}/ ...")
    documents = load_documents(DATA_DIR)
    if not documents:
        print(f"No .txt or .pdf files found in {DATA_DIR}/. Add some and re-run.")
        return
    print(f"Found {len(documents)} document(s): {[d['filename'] for d in documents]}")

    # Chunk everything, remembering which file each chunk came from
    all_chunks, metadatas, ids = [], [], []
    chunk_id = 0
    for doc in documents:
        for chunk in chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP):
            all_chunks.append(chunk)
            metadatas.append({"source": doc["filename"]})
            ids.append(f"chunk_{chunk_id}")
            chunk_id += 1
    print(f"Split into {len(all_chunks)} chunks.")

    # sentence-transformers runs locally and is free - no API key needed
    # for this step. First run downloads the model (~80MB), then it's cached.
    print("Loading embedding model (first run downloads it, then it's cached)...")
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=DB_DIR)
    # Start fresh each time ingest.py runs, so old/deleted files don't linger
    try:
        client.delete_collection("documents")
    except Exception:
        pass
    collection = client.create_collection("documents", embedding_function=embed_fn)

    print("Embedding chunks and storing them in the vector database...")
    collection.add(documents=all_chunks, metadatas=metadatas, ids=ids)

    print(f"Done. Vector database saved to ./{DB_DIR}/")
    print("Next: run 'python ask.py' to start asking questions.")


if __name__ == "__main__":
    main()