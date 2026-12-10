# D&D 5e Rules Engine

A hybrid RAG + function-calling rules assistant for D&D 5th Edition, powered by the SRD 5.2.1 and Claude.

**Live demo:** https://dandd-rules-engine-production.up.railway.app

Ask questions about spells, monsters, conditions, class features, and general mechanics. Answers are drawn strictly from the System Reference Document — the assistant will tell you if something isn't covered there.

## How it works

1. Your question is embedded and matched against ~1,900 chunks of SRD content in a ChromaDB vector store.
2. Relevant passages are passed to Claude along with your question.
3. Claude can call search tools to retrieve additional passages before answering.
4. The answer cites only SRD content — no guessing from general knowledge.

## Tech stack

- **[FastAPI](https://fastapi.tiangolo.com/)** — web server and API
- **[ChromaDB](https://www.trychroma.com/)** — local vector store
- **[sentence-transformers](https://www.sbert.net/)** — text embeddings (`all-MiniLM-L6-v2`)
- **[Anthropic Claude API](https://www.anthropic.com/)** — LLM with tool use
- **[Railway](https://railway.app/)** — deployment
- **[slowapi](https://github.com/laurentS/slowapi)** — rate limiting (20 requests/hour per IP)

## Running locally

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your_key_here
python api.py
```

Then open http://localhost:8080.

To rebuild the vector store from the SRD source files:

```bash
python scripts/ingest_srd52.py
```

## Legal

This work includes material from the System Reference Document 5.2.1 ("SRD 5.2.1") by Wizards of the Coast LLC, available at https://www.dndbeyond.com/srd. The SRD 5.2.1 is licensed under the Creative Commons Attribution 4.0 International License, available at https://creativecommons.org/licenses/by/4.0/legalcode.
