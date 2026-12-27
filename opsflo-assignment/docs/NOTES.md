# Assumptions
- Complaints are in English and describe one issue.
- Unclear equipment faults are `Unknown`; priority still reflects severity (a stopped machine is High).
- The documents are self-written sample material, not real equipment manuals.

# Trade-offs
| Choice | Alternative | Why |
|---|---|---|
| SQLite | PostgreSQL | No server needed |
| LLM with rule fallback | LLM only | Runs without a key or during outages |
| Plain Python pipeline | LangChain | Fewer dependencies, easier to explain |
| Paragraph chunking | Fixed-size only | Each paragraph is one topic |
| Rebuild index per run | Incremental | Simple and never stale; fine for a few files |

# Limitations
- Rules use keyword prefixes: they miss synonyms and ignore negation ("no smoke").
- The distance limit is a heuristic; it needs tuning on labelled questions.
- Prompt instructions reduce, but cannot guarantee against, unsupported LLM answers.

# Production improvements
- Human review of High and Unknown complaints; authentication and audit logs; PostgreSQL.
- A labelled evaluation set, reranking, document versioning, incremental indexing.
- Retries, monitoring, containerisation and CI.
