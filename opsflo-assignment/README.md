# OpsFlo AI Developer Intern Assessment

- **Task 1**: Intelligent Maintenance Agent (LLM + rules, SQLite)
- **Task 4**: Retrieval-Based Assistant (RAG with ChromaDB)

## Setup (Python 3.10+)
    python -m venv venv
    source venv/bin/activate        # Windows: venv\Scripts\activate
    pip install -r requirements.txt
    cp .env.example .env            # Windows: copy .env.example .env

Put a free Groq key (console.groq.com) in `LLM_API_KEY`. Any OpenAI-compatible API works.
Without a key, Task 1 uses rules and Task 4 returns the top chunk verbatim.

## Run
    cd task1_maintenance_agent
    python main.py "Motor is overheating"
    python main.py --file sample_io/inputs.txt
    python main.py --list
    python -m unittest

    cd ../task4_rag_assistant
    python main.py "Why is the conveyor belt vibrating?"
    python main.py --file sample_io/questions.txt

The first Task 4 run downloads the MiniLM embedding model (internet needed).
Offline, set `EMBEDDER=hash` (word matching only, not semantic).

## How it works
**Task 1:** complaint -> LLM (JSON) or rules -> Pydantic validation -> SQLite -> JSON output.

**Task 4:** documents -> paragraph chunks (500 chars, 50 overlap for long ones) -> embeddings
-> ChromaDB (cosine) -> top 3 within a distance limit -> LLM -> answer. Retrieved chunks are
printed and logged to `logs/retrieval.jsonl`.

## Sample inputs and outputs
In each task's `sample_io/`. The committed outputs were produced **without an LLM**
(rules for Task 1; hash embedder and extractive answers for Task 4).

See `docs/NOTES.md` for assumptions, trade-offs and production improvements.
