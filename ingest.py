"""
ingest.py — Embed the chunks produced by chunker.py into a local Chroma
vector store. Every chunk keeps its section number, title and page range as
metadata, which is what makes the citations in chat.py verifiable.

Requires: GOOGLE_API_KEY in a .env file, and chunks.json (run chunker.py first).

Usage:
    python ingest.py
"""

import json
import os
import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

DB_DIR = "db"
COLLECTION = "regulatory_doc"


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit(
            "GOOGLE_API_KEY not set.\n"
            "Copy .env.example to .env and add your key "
            "(free key: aistudio.google.com)"
        )

    with open("chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    docs = [
        Document(
            page_content=c["text"],
            metadata={
                "section": c["section"],
                "title": c["title"],
                "pages": c["pages"],
                "chunk_id": c["id"],
            },
        )
        for c in chunks
    ]

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

    Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=COLLECTION,
    )
    print(f"Embedded {len(docs)} chunks into ./{DB_DIR} (collection '{COLLECTION}')")


if __name__ == "__main__":
    main()
