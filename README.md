# DocChat — Document Q&A with Hybrid RAG and Cited Answers

Ask questions about a document set, get answers that cite their sources, and get an honest
refusal when the documents do not contain the answer.

![DocChat screenshot](docs-screenshot.png)

## Why this exists

Most RAG demos stuff top-k chunks into a prompt and hope. This one treats retrieval quality
and groundedness as the product:

- **Hybrid retrieval** — BM25 (lexical) and MiniLM sentence embeddings (semantic), fused with
  Reciprocal Rank Fusion. Lexical catches exact terms like invoice codes; semantic catches
  paraphrase ("money back" → refund policy). Neither can sink a clearly good hit.
- **Sentence-window chunking** with overlap, so retrieved passages are quotable with context.
- **Confidence floor** — below a similarity threshold the system refuses ("The documents do
  not cover this") instead of hallucinating an answer.
- **Citations as UI** — every claim carries a `[n]` chip; clicking it highlights the exact
  source passage with its retrieval scores visible.
- **Works without an LLM** — extractive synthesis composes cited answers from retrieved
  sentences (8 ms latency). Set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` and it upgrades to
  grounded LLM generation, prompted to answer only from the passages with enforced citations.

## Run it

```bash
npm install
npm start        # first run downloads the MiniLM model (~25 MB)
# open http://localhost:3210
```

Drop your own `.md` / `.txt` files into `docs/` and restart — they are chunked and indexed
on boot.

## Architecture

```
docs/*.md ──► ingest.js (sentence-window chunking)
                  │
                  ▼
          retrieve.js ── BM25 index ──┐
                  │                   ├── RRF fusion ──► top-k with confidence floor
                  └── MiniLM embeddings ┘
                  │
                  ▼
          answer.js ── extractive composer (no key) / grounded LLM (key present)
                  │
                  ▼
          server.js (Express API) ──► public/ chat UI with citation highlighting
```

Built by Muhammad Umar — github.com/mumar5112003
