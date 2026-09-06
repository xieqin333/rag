# AGENTS.md

## Project

本地知识库 RAG 平台 (Local Knowledge Base RAG Platform) — Flask web app + Ollama. Single package, no monorepo, no tests, no CI.

## Run

```bash
# Start the server (runs on 127.0.0.1:5000)
python app.py
# run.py does the same thing
```

`OLLAMA_HOST` env var overrides the default `http://localhost:11434`. Ollama must be running for chat/embed features; the app falls back to `HashEmbedder` (offline feature hashing) if Ollama is unreachable.

## Architecture

- `app.py` — Flask app, all routes, entry point. `main()` calls `store.init_db()` then starts Flask.
- `config.py` — All config: `DB_PATH`, `UPLOAD_DIR`, `OLLAMA_HOST`, `DEFAULT_SETTINGS`, `DATA_DIR`.
- `knowledge/` — Core package (`__init__.py` is empty):
  - `chunker.py` — Character-based recursive text splitting (paragraph/sentence-aware).
  - `embedder.py` — `OllamaEmbedder` → `HashEmbedder` fallback via `make_embedder()`.
  - `ollama.py` — Thin HTTP client for Ollama API (chat, embed, tags, version).
  - `parser.py` — File parsers: PDF, DOCX, XLSX, PPTX, text, HTML, CSV, ZIP, images (skipped).
  - `vectorstore.py` — SQLite (WAL mode) + in-memory numpy cosine similarity search.
- `templates/` — Jinja2 HTML (Chinese UI). `layout.html` is the base.
- `static/` — `css/style.css`, `js/main.js`.
- `data/` — SQLite DB (`app.db`) + file uploads (`uploads/`).

## Key Data Flow

1. Upload → `parser.extract_file()` → `chunker.split_into_chunks()` → `embedder.embed_batch()` → `vectorstore.add_chunks()`
2. Search → `vectorstore.search_chunks()` (cosine similarity on stored embeddings)
3. Chat → optional RAG retrieval → `ollama_lib.stream_chat()` (SSE)

## Gotchas

- No virtual environment — packages installed in system Python 3.14. Use `pip install -r requirements.txt` if needed.
- SQLite DB is at `data/app.db` with WAL mode; don't delete `app.db-shm` / `app.db-wal`.
- `knowledge/` is a package, not a standalone lib. Import via `knowledge.vectorstore`, `knowledge.embedder`, etc.
- `data/uploads/<kb_id>/` holds uploaded files keyed by knowledge base ID.
- Leftover log/error files (`rag.log`, `rag.err`, `fg2.err`, `fg3.err`, `cdp5.txt`) are from prior runs — ignore, not part of the project.
