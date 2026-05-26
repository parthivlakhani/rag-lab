# RAG Lab

**A hands-on playground to learn, build, and compare RAG pipelines on your own documents.**

RAG Lab is a self-hosted web app that lets you upload files, pick a retrieval strategy, attach your LLM provider keys, and chat with full visibility into retrieved chunks and pipeline traces. It is designed for learning — run the same data through Naive RAG, Hybrid RAG, CRAG, and more side by side and see how each one behaves.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

---

## Features

| Feature | Description |
| -------- | ------------ |
| **7 RAG pipelines** | Naive, Vectorless (BM25), Hybrid, Rerank, CRAG, Contextual, Parent-Document |
| **Multi-file data sources** | Named collections; upload many files per source (PDF, DOCX, TXT, MD, HTML, CSV) |
| **Multi-source pipelines** | Attach one or more data sources to a single pipeline |
| **Bring your own keys** | OpenAI, Anthropic, Gemini, OpenRouter, or local Ollama |
| **Encrypted API keys** | Fernet (AES-128-CBC + HMAC) at rest; only masked keys shown in UI |
| **Inspectable answers** | Every response includes retrieved sources + step-by-step trace |
| **Minimal UI** | FastAPI + Jinja2 + Tailwind CDN — no frontend build step |

---

## RAG pipelines

| ID | Name | Summary |
| --- | --- | --- |
| `naive` | **Naive RAG** | Chunk → embed → vector search → stuff context into prompt |
| `vectorless` | **Vectorless RAG** | Pure BM25 keyword retrieval — no embeddings, strong baseline |
| `hybrid` | **Hybrid RAG** | Dense + sparse retrieval fused with Reciprocal Rank Fusion (RRF) |
| `rerank` | **Rerank RAG** | Hybrid retrieval + cross-encoder reranking (LLM fallback) |
| `crag` | **Corrective RAG** | LLM grades doc relevance; falls back to web search when needed |
| `contextual` | **Contextual RAG** | LLM prepends situating context to each chunk before indexing |
| `parent` | **Parent-Document RAG** | Retrieve small child chunks; return larger parent chunks for context |

---

## Architecture

```mermaid
flowchart LR
    subgraph UI
        A[Browser]
    end
    subgraph App
        B[FastAPI]
        C[Auth / JWT]
        D[Pipeline Registry]
    end
    subgraph Storage
        E[(SQLite)]
        F[(ChromaDB)]
        G[BM25 pickle]
        H[File storage]
    end
    subgraph Providers
        I[OpenAI / Anthropic / Gemini / OpenRouter / Ollama]
    end

    A --> B
    B --> C
    B --> D
    B --> E
    D --> F
    D --> G
    B --> H
    D --> I
```

**Indexing flow:** upload files → chunk text → (optional LLM enrichment) → embed / BM25 index → mark pipeline `ready`.

**Query flow:** user question → retrieve chunks → build prompt → LLM answer → return sources + trace.

---

## Quick start

### Prerequisites

- Python 3.10+
- An API key from your chosen provider **or** [Ollama](https://ollama.com) for local models

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/rag-lab.git
cd rag-lab

python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Environment

```bash
cp .env.example .env
```

Generate secrets and add them to `.env`:

```bash
python -c "import secrets; print('SECRET_KEY=' + secrets.token_urlsafe(64))"
python -c "from cryptography.fernet import Fernet; print('ENCRYPTION_KEY=' + Fernet.generate_key().decode())"
```

| Variable | Required | Description |
| -------- | -------- | ----------- |
| `SECRET_KEY` | Yes | JWT signing key |
| `ENCRYPTION_KEY` | Yes | Fernet key for encrypting stored API keys |
| `DATABASE_URL` | No | Default: `sqlite:///./rag_app.db` |
| `STORAGE_DIR` | No | Uploaded files directory |
| `CHROMA_DIR` | No | ChromaDB persistence directory |
| `OLLAMA_HOST` | No | Default: `http://localhost:11434` |

> **Important:** If you regenerate `ENCRYPTION_KEY`, previously saved API keys cannot be decrypted.

### 3. Run

```bash
python run.py --reload
```

Open **http://127.0.0.1:8000**

### 4. First use

1. **Register** an account  
2. **Settings** → add an API key (or skip and use Ollama)  
3. **Data** → create a data source and upload one or more files  
4. **Pipelines** → create a pipeline, pick type + data sources + models  
5. **Chat** when status is `ready` — expand **Sources** and **Trace** to learn what happened  

### Optional: free local models (Ollama)

```bash
ollama pull llama3.1
ollama pull nomic-embed-text
```

Use `ollama` as both LLM and embedding provider when creating a pipeline.

---

## Project structure

```
rag-lab/
├── app/
│   ├── main.py              # FastAPI app
│   ├── models.py            # SQLAlchemy models
│   ├── auth.py              # JWT + bcrypt
│   ├── crypto.py            # Fernet key encryption
│   ├── routers/             # HTTP routes (pages + API)
│   ├── rag/
│   │   ├── base.py          # BaseRAGPipeline interface
│   │   ├── registry.py      # Pipeline discovery
│   │   ├── loaders.py       # Document parsing
│   │   ├── chunking.py      # Token-based chunking
│   │   ├── providers.py     # LLM + embedding providers
│   │   ├── vector_store.py  # ChromaDB wrapper
│   │   ├── bm25_store.py    # BM25 index
│   │   └── pipelines/       # One file per RAG strategy
│   └── templates/           # Jinja2 HTML
├── storage/                 # User uploads (gitignored)
├── chroma_db/               # Vector + BM25 persistence (gitignored)
├── run.py
├── requirements.txt
└── .env.example
```

---

## Adding a custom pipeline

1. Create `app/rag/pipelines/my_pipeline.py`
2. Subclass `BaseRAGPipeline`, set `type_id`, `display_name`, `description`, `default_config`
3. Implement `index(full_text)` and `query(question) -> RAGResponse`
4. Decorate with `@register`
5. Import the module in `app/rag/registry.py` → `load_all()`

The new pipeline appears automatically on **Pipelines → New pipeline**.

---

## Tech stack

- **Backend:** FastAPI, SQLAlchemy, Pydantic  
- **Auth:** JWT (HTTP-only cookie), bcrypt  
- **Vector store:** ChromaDB  
- **Sparse retrieval:** rank-bm25  
- **Embeddings / LLM:** OpenAI, Anthropic, Google Gemini, OpenRouter, Ollama  
- **UI:** Jinja2, Tailwind CSS (CDN), vanilla JS  

---

## License

MIT — see [LICENSE](LICENSE) if present, or add your own.
