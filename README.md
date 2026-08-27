# Regulatory Document Q&A with Automated Evaluation

A retrieval system for long technical documents, where a confidently wrong
answer is worse than no answer.

Built and evaluated against a real EMA guideline: ICH Q1A(R2), *Stability
Testing of New Drug Substances and Products*.

**Python · LangChain · LangGraph · ChromaDB · Google Gemini**

---

## The problem

Standard RAG splits documents by character count. On a regulatory document
that means a rule gets separated from its exception, and the system answers
with half a requirement. In a compliance context that is worse than saying
nothing, because the answer looks confident and cites a real source.

Two things have to be true for a system like this to be usable:

1. Every answer traces to a specific section a human can go and check
2. When the answer is not in the document, the system says so instead of
   producing something plausible

---

## Approach

**Structure-aware parsing.** The document is split along its own numbered
section headings rather than by character count, so a rule is never separated
from its exception. The parser is hardened against three failure modes a
naive regex gets wrong:

- Numbered list items that impersonate headings (`1. If the submission includes...`)
- Table-of-contents lines with dot leaders (`Objectives ...... 4`)
- Words broken by bad character spacing in the source PDF (`inte nded`)

**Verifiable citations.** Every chunk carries its section number, title and
page range as metadata. The answer cites the section it came from, so a
reviewer can open the source and confirm it in seconds. Sections longer than
1,800 characters are sub-split along paragraph breaks with one paragraph of
overlap, so context is not lost at the seam.

**Constrained generation.** A LangGraph agent (`retrieve -> answer`) that
answers only from retrieved context. No fallback to model knowledge. When
retrieval returns nothing relevant, it returns a fixed refusal sentence
rather than improvising. The refusal string is fixed and exact so that it is
machine-checkable, which is what makes the evaluation below possible.

**Rate-limit handling.** Pacing and backoff that read the server's own
suggested retry interval out of the error response rather than guessing at a
sleep duration.

---

## Evaluation

This is the part most RAG repositories skip.

Instead of manual spot-checks, the system is scored by an automated harness
against 15 ground-truth questions defined in `eval_set.json`:

| Type | Check | Result |
|---|---|---|
| Answerable × 10 | Fact grounded in source **and** correct section cited | 10 / 10 |
| Out-of-scope × 5 | System refuses instead of inventing an answer | 5 / 5 |
| **Overall** | Grounding, citation accuracy, refusal behaviour | **15 / 15** |

The refusal row is the one that matters. Getting a fact right is table
stakes. Declining to answer when the document does not contain the answer is
the behaviour that makes the system safe to put in front of someone who will
act on the output.

The five out-of-scope questions are deliberately adjacent-sounding rather
than absurd: GDPR compliance, cybersecurity policy, equipment cost, a
contact email, and implementation language. All are plausible things to ask
about a pharmaceutical submission and none are in the guideline.

Every code change can be re-scored in minutes:

```bash
python evaluate.py
```

---

## Files

| File | Job |
|---|---|
| `chunker.py` | Splits the PDF along its own section structure, writes `chunks.json` |
| `ingest.py` | Embeds the chunks with metadata into a local Chroma store |
| `chat.py` | The LangGraph agent: retrieve, then answer with citations or refuse |
| `evaluate.py` | Scores the live system against the ground-truth set |
| `eval_set.json` | The 15 ground-truth questions |

---

## Running it

```bash
git clone https://github.com/zsufyan86/regulatory-doc-qa.git
cd regulatory-doc-qa

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

Add your Gemini API key (free from [aistudio.google.com](https://aistudio.google.com)):

```bash
cp .env.example .env              # Windows: copy .env.example .env
# then open .env and paste your key
```

Build the index:

```bash
python chunker.py guideline.pdf   # prints the section map
python ingest.py                  # embeds to ./db
```

Ask a question:

```bash
python chat.py
```

Run the evaluation:

```bash
python evaluate.py
```

---

## Honest limitations

- The heading parser handles standard numbered guidelines. A document with
  an unusual layout, heavy tables or annexes needs a layout-aware parser.
- No reranking or query rewriting yet. Retrieval is a single semantic pass
  over the top 6 chunks.
- The eval set is 15 hand-written questions. Production use needs hundreds,
  authored by domain experts rather than the engineer.

## What I would build next

- **Layout-aware parsing** with a document-structure model instead of a
  regex, so chunking survives documents it has not seen
- **Parent-child retrieval**: search small chunks for precision, answer from
  the full parent section for completeness
- **Agent-based navigation** with discrete tools (list sections, read
  section, exact search, semantic search) instead of a single retrieval pass
- **Adversarial eval cases** designed specifically to induce a confident
  wrong answer, which is the failure mode that actually costs money

---

## Acknowledgement

The source document is ICH Q1A(R2) (CPMP/ICH/2736/99), published by the
European Medicines Agency. Reproduction is permitted for non-commercial
purposes provided the EMEA is acknowledged.

---

**Muhammad Sufyan Zahid** · AI Automation Engineer

[Portfolio](https://sufyan-zahid.netlify.app) ·
[LinkedIn](https://www.linkedin.com/in/sufyanzahid-automation/) ·
zsufyan86@gmail.com
