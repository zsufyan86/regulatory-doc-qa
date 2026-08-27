"""
evaluate.py — Automated evaluation harness for the regulatory RAG system.

The system is not trusted, it is measured. Every run scores the live system
against a ground-truth set (eval_set.json) on three things: grounding,
citation accuracy, and refusal behaviour on out-of-scope questions. Prints a
per-question table and an overall pass rate.

NOTE ON PACING: the Gemini free tier allows roughly 5 requests per minute, so
this script deliberately waits between questions (PACE_SECONDS) and backs off
when the API says to slow down, reading the server's own suggested retry
interval rather than guessing. A 15-question run takes about 4 minutes.

Requires: GOOGLE_API_KEY in a .env file, and a built ./db
          (run chunker.py + ingest.py first).
Usage:    python evaluate.py
"""

import json
import os
import re
import sys
import time

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from chat import build_graph, REFUSAL, DB_DIR, COLLECTION

load_dotenv()

PACE_SECONDS = 14      # ~4.3 requests/minute, safely under the 5/min free cap
MAX_RETRIES = 4        # retries per question on quota errors


def get_answer(state):
    raw = state["answer"]
    if isinstance(raw, list):
        return "".join(b.get("text", "") for b in raw if isinstance(b, dict))
    return str(raw)


def ask_with_backoff(app, question):
    """Invoke the graph; on a 429 quota error, wait the suggested time and retry."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return app.invoke({"question": question, "docs": [], "answer": ""})
        except Exception as e:
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                m = re.search(r"retry.*?(\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                wait = float(m.group(1)) + 2 if m else 35
                print(f"    (rate limit hit — waiting {wait:.0f}s, attempt {attempt}/{MAX_RETRIES})")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError("Still rate-limited after retries — wait a minute and rerun.")


def run():
    if not os.environ.get("GOOGLE_API_KEY"):
        sys.exit(
            "GOOGLE_API_KEY not set.\n"
            "Copy .env.example to .env and add your key."
        )

    with open("eval_set.json", encoding="utf-8") as f:
        eval_set = json.load(f)

    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vectorstore = Chroma(persist_directory=DB_DIR, collection_name=COLLECTION,
                         embedding_function=embeddings)
    llm = ChatGoogleGenerativeAI(model="gemini-flash-lite-latest", temperature=0, max_retries=0)
    app = build_graph(vectorstore, llm)

    n_total = len(eval_set["answerable"]) + len(eval_set["must_refuse"])
    print(f"Running {n_total} eval questions (paced for free-tier limits, ~{n_total*PACE_SECONDS//60} min)...\n")

    total = passed = 0
    rows = []

    for i, item in enumerate(eval_set["answerable"], 1):
        print(f"  [{i}/{n_total}] {item['q'][:60]}")
        state = ask_with_backoff(app, item["q"])
        answer = get_answer(state)
        retrieved = {d.metadata["section"] for d in state["docs"]}
        grounded = all(kw.lower() in answer.lower() for kw in item["expect_contains"])
        cited = (item["expect_section"] in answer) or (item["expect_section"] in retrieved)
        ok = grounded and cited and (REFUSAL not in answer)
        total += 1; passed += int(ok)
        rows.append(("ANSWER", item["q"][:52], "PASS" if ok else "FAIL",
                     f"grounded={grounded} cited={cited}"))
        time.sleep(PACE_SECONDS)

    for j, item in enumerate(eval_set["must_refuse"], len(eval_set["answerable"]) + 1):
        print(f"  [{j}/{n_total}] {item['q'][:60]}")
        state = ask_with_backoff(app, item["q"])
        answer = get_answer(state)
        refused = REFUSAL in answer
        total += 1; passed += int(refused)
        rows.append(("REFUSE", item["q"][:52], "PASS" if refused else "FAIL",
                     "refused" if refused else "HALLUCINATED"))
        time.sleep(PACE_SECONDS)

    print("\n" + "=" * 78)
    print("REGULATORY RAG — EVALUATION REPORT")
    print("=" * 78)
    print(f"{'TYPE':<7} {'QUESTION':<54} {'RESULT':<5} DETAIL")
    print("-" * 78)
    for typ, q, res, detail in rows:
        print(f"{typ:<7} {q:<54} {res:<5} {detail}")
    print("-" * 78)
    print(f"OVERALL: {passed}/{total} passed  ({100*passed/total:.0f}%)")
    print("=" * 78)


if __name__ == "__main__":
    run()
