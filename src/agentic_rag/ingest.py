"""Load markdown + PDF documents from `data/raw/` into a persistent Chroma store.

Run: `python -m agentic_rag.ingest`

Idempotent: drops and recreates the collection every run so re-ingestion never
leaves stale documents. Chunk size is tuned for the sample corpus (small,
factual monthly reports). For a different domain you'd retune.
"""

from __future__ import annotations

import argparse
import contextlib
from pathlib import Path

from langchain_chroma import Chroma
from langchain_community.document_loaders import PyMuPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import get_settings
from .embeddings import get_embeddings

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def load_documents(raw_dir: Path) -> list[Document]:
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw data directory does not exist: {raw_dir}")

    docs: list[Document] = []
    for path in sorted(raw_dir.iterdir()):
        if path.is_dir() or path.name.startswith("."):
            continue
        suffix = path.suffix.lower()
        source_id = path.stem
        if suffix in {".md", ".txt"}:
            loaded = TextLoader(str(path), encoding="utf-8").load()
        elif suffix == ".pdf":
            loaded = PyMuPDFLoader(str(path)).load()
        else:
            continue
        for d in loaded:
            d.metadata.setdefault("source", path.name)
            d.metadata.setdefault("source_id", source_id)
            docs.append(d)
    return docs


def build_index(reset: bool = True) -> Chroma:
    settings = get_settings()
    raw_dir = Path(settings.data_raw_dir)
    docs = load_documents(raw_dir)
    if not docs:
        raise RuntimeError(f"No documents found in {raw_dir}. Run scripts/generate_sample_data.py")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )
    chunks = splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    embeddings = get_embeddings()
    persist_dir = settings.chroma_persist_dir
    collection = settings.chroma_collection

    if reset:
        # Recreate collection; easier than diffing.
        tmp = Chroma(
            collection_name=collection,
            embedding_function=embeddings,
            persist_directory=persist_dir,
        )
        with contextlib.suppress(Exception):
            tmp.delete_collection()

    store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection,
        persist_directory=persist_dir,
    )
    print(f"Ingested {len(docs)} documents → {len(chunks)} chunks into '{collection}' at {persist_dir}")
    return store


def open_index() -> Chroma:
    settings = get_settings()
    return Chroma(
        collection_name=settings.chroma_collection,
        embedding_function=get_embeddings(),
        persist_directory=settings.chroma_persist_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest raw docs into Chroma.")
    parser.add_argument("--no-reset", action="store_true", help="Append to existing collection.")
    args = parser.parse_args()
    build_index(reset=not args.no_reset)


if __name__ == "__main__":
    main()
