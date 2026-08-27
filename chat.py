"""
chat.py — Chat with a regulatory document, with citations. Built as a small
LangGraph agent: retrieve -> answer. The model is hard-constrained to answer
ONLY from retrieved sections and to cite them; if the answer isn't in the
document, it says so instead of guessing (the non-negotiable rule in
regulated domains).

Requires: GOOGLE_API_KEY in a .env file (copy .env.example to .env).

Usage:
    python chat.py
"""

import os
import sys
from typing import List, TypedDict

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langgraph.graph import END, StateGraph

load_dotenv()

DB_DIR = "db"
COLLECTION = "regulatory_doc"
TOP_K = 6

REFUSAL = "This information is not present in the provided document."

SYSTEM_PROMPT = """You are a regulatory-document assistant. Answer the user's
question using ONLY the context sections provided below. Rules:
1. Every claim must cite its source like (Section 2.1) using the section
   numbers given in the context labels.
2. If the context does not contain the answer, reply EXACTLY:
   "{refusal}"
   Do not use outside knowledge. Do not guess.
3. Be concise and precise. Quote key phrases where exactness matters.

Context sections:
{context}
"""


class ChatState(TypedDict):
    question: str
    docs: List[Document]
    answer: str


def build_graph(vectorstore, llm):
    def retrieve(state: ChatState) -> ChatState:
        docs = vectorstore.similarity_search(state["question"], k=TOP_K)
        return {**state, "docs": docs}

    def answer(state: ChatState) -> ChatState:
        context = "\n\n".join(
            f"[Section {d.metadata['section']} — {d.metadata['title']} "
            f"(pages {d.metadata['pages']})]\n{d.page_content}"
            for d in state["docs"]
        )
        messages = [
            ("system", SYSTEM_PROMPT.format(context=context, refusal=REFUSAL)),
            ("human", state["question"]),
        ]
        result = llm.invoke(messages)
        return {**state, "answer": result.content}

    graph = StateGraph(ChatState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("answer", answer)
    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit(
            "GOOGLE_API_KEY not set.\n"
            "Copy .env.example to .env and add your key "
            "(free key: aistudio.google.com)"
        )

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(
        persist_directory=DB_DIR,
        collection_name=COLLECTION,
        embedding_function=embeddings,
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-flash-lite-latest", temperature=0, max_retries=3
    )

    app = build_graph(vectorstore, llm)

    print("Regulatory document chat — type a question, or 'exit'.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question or question.lower() in {"exit", "quit"}:
            break

        state = app.invoke({"question": question, "docs": [], "answer": ""})

        # The model client can return either a plain string or a list of
        # content blocks depending on the response. Handle both.
        raw_answer = state["answer"]
        if isinstance(raw_answer, list):
            if len(raw_answer) > 0 and isinstance(raw_answer[0], dict):
                parsed_answer = "".join(
                    block.get("text", "") for block in raw_answer if "text" in block
                )
            else:
                parsed_answer = "".join(str(item) for item in raw_answer)
        else:
            parsed_answer = str(raw_answer)

        print("\nAssistant:\n" + parsed_answer)
        print("\nRetrieved sections:")
        seen = set()
        for d in state["docs"]:
            key = d.metadata["section"]
            if key not in seen:
                seen.add(key)
                print(f"   - Section {d.metadata['section']} — "
                      f"{d.metadata['title']} (pages {d.metadata['pages']})")
        print()


if __name__ == "__main__":
    main()
