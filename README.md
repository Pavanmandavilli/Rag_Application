# Document Q&A Agent

## Project description

Upload PDF documents and ask questions about their content. The app searches the documents, returns an answer with page citations, and says **"I don't know."** when it cannot give a supported answer.

## Architecture

The project is a modular FastAPI backend for retrieval-augmented generation (RAG). LangGraph coordinates question answering, PostgreSQL with pgvector stores the document index, and LangChain combines semantic and keyword search. Guardrails screen input and output, and evaluations run offline.

```mermaid
flowchart TD
    Client[Client] --> Upload["POST /documents"]
    Client --> Ask["POST /ask"]

    Upload --> Extract[Extract PDF text and page numbers]
    Extract --> Screen{Unwanted instructions?}
    Screen -->|Detected| Reject[Reject entire upload with HTTP 422]
    Screen -->|Cleared| Index[Redact text, split by page, and embed]
    Index --> DB[(PostgreSQL and pgvector)]
    Index --> PDF[(Original PDF in docs/)]

    Ask --> Guard[Screen question and redact sensitive values]
    Guard -->|Blocked| Refuse[Return refusal]
    Guard -->|Allowed| Route[LangGraph Router Agent]
    Route -->|Small talk| Reply[Prepare friendly reply]
    Route -->|Out of scope| Refuse
    Route -->|Document question| Search[Hybrid retrieval with HNSW and BM25]
    DB --> Search
    Search --> Sources[Screen and redact retrieved chunks]
    Sources -->|No usable chunks| Refuse
    Sources -->|Usable chunks| Draft[Answer Agent buffers and guards draft]
    Draft -->|Refusal| Refuse
    Draft -->|Checker enabled| Check[Checker Agent]
    Draft -->|Checker disabled| Final[Guarded answer and citations via SSE]
    Check -->|Accepted| Final
    Check -->|Retry available| Draft
    Check -->|Retries exhausted| Refuse
    Reply --> Final
    Refuse --> Final
```

| Component | Responsibility |
| --- | --- |
| [API](app/api) | Accepts PDF uploads and questions. Delivers answers and citations through SSE and offers a WebSocket for progress updates. |
| [Ingestion](app/ingestion) and [guardrails](app/guard) | Screen uploads before saving or indexing. Mask recognized PII and credentials in indexed text, user questions, retrieved chunks, and responses. |
| [Hybrid retrieval](app/retrieval) | Uses `PGVectorStore.as_retriever()` for cosine similarity with an HNSW index and a cached `BM25Retriever` for keyword matches. `EnsembleRetriever` combines both rankings with equal weights using Reciprocal Rank Fusion. |
| [Question answering](app/agents) | Runs the Router, Retriever, Answer, and Checker agents. Supports Gemini, Groq, and OpenRouter as model providers. |
| [Offline evaluations](app/evals) | Reads a labeled JSONL dataset and runs retrieval-only or full-pipeline evaluations. The JSON report includes per-question results, ranking metrics, citation metrics, and RAGAS scores in full mode. Dataset updates are manual. |

See [How the endpoints work](#how-the-endpoints-work) for upload and response behavior, and [Evaluations](#evaluations) for the commands.

## Tech stack

- Python and FastAPI for the API
- LangGraph to manage the question-answering flow
- LangChain for hybrid search with PGVectorStore, BM25Retriever and EnsembleRetriever
- PostgreSQL with pgvector to store and search document chunks
- Sentence Transformers to create text embeddings
- Gemini by default; OpenRouter and Groq are also supported
- LangSmith for LangGraph tracing and observability
- Docker Compose to run the API and database
- Server-Sent Events (SSE) for `/ask` responses

## Folder structure

```text
app/
├── agents/       # Router, retriever, answer and checker agents
├── api/          # API routes and dependencies
├── chunking/     # Splits document text into chunks
├── core/         # Settings and shared decorators
├── embeddings/   # Text embedding model
├── evals/        # Offline retrieval and RAGAS evaluations
├── guard/        # Instruction screening and sensitive data redaction
├── ingestion/    # PDF loading and text extraction
├── llm/          # Gemini, OpenRouter and Groq providers
├── prompts/      # Prompts used by the agents
├── retrieval/    # Hybrid keyword and vector search
├── schemas/      # Data models
├── utils/        # Shared utilities
└── vector_db/    # PostgreSQL and pgvector operations

docs/             # Uploaded PDFs
logs/             # Application logs
docker-compose.yml
Dockerfile
```

## How the endpoints work

### `POST /documents`

1. Checks that the upload is a PDF and within the size limit.
2. Extracts text and page numbers.
3. Screens the extracted text for unwanted instructions. A match rejects the whole upload with HTTP 422 and the message “This document contains unwanted instructions. Please review it and upload it again.”
4. Redacts detected sensitive values before splitting and embedding text. Chunk citations keep their original PDF page numbers.
5. Saves the accepted PDF and index, then returns the document name, page count and chunk count.

```mermaid
flowchart TD
    A[PDF upload] --> B{PDF valid and within size limit?}
    B -- No --> C[Return error]
    B -- Yes --> D[Extract page text]
    D --> S{Unwanted instructions detected?}
    S -- Yes --> R[Reject the whole upload]
    S -- No --> E[Redact and split text into page-level chunks]
    E --> F[Create embeddings]
    F --> G[Save PDF and index chunks in PostgreSQL]
    G --> H[Return document details]
```

### `POST /ask`

1. Screens the question for unwanted instructions and masks detected PII and secrets before routing. Blocked and out-of-scope questions get **"I don't know."**
2. Runs vector and keyword search concurrently. LangChain's `EnsembleRetriever` combines the rankings using equal weights.
3. If no relevant chunks are found, returns **"I don't know."**
4. The LLM drafts an answer using screened and redacted chunks. The app buffers the draft and masks detected sensitive values before checking it.
5. The API sends the guarded final answer as one `token` event, followed by `answer`, `citations`, and `done`. Progress events can arrive while the answer is being prepared.

```mermaid
flowchart TD
    A[Question] --> P[Screen and redact question]
    P -->|Blocked| D[Send refusal]
    P -->|Allowed| B[Route request]
    B -->|Small talk| C[Send friendly reply]
    B -->|Out of scope| D[Send refusal]
    B -->|Document question| E[Hybrid search: BM25 and vector similarity]
    E --> S[Screen and redact retrieved text]
    S --> F{Relevant chunks found?}
    F -- No --> D
    F -- Yes --> G[Generate and guard draft]
    G --> H[Check answer and citations]
    H --> I[Send final answer and citations]
```

### Guardrails

The text rules cover common prompt overrides, credential disclosure requests, and select harmful instructions. Redaction covers common credentials and sensitive fields such as emails, phone numbers, US Social Security numbers, and card numbers. Coverage depends on recognized wording and formats. Quoted examples can trigger rejection, and obfuscated instructions, unlabelled personal details, and text in images can be missed.

Detected sensitive text is masked in newly indexed chunks and when retrieved chunks are prepared for the answer. Accepted original PDFs remain in the private `docs/` directory, and older database rows retain their original indexed text. Protect access to both stores.

### Hybrid retrieval

`PGVectorStore.as_retriever()` embeds the question with the same Sentence Transformer used for uploads and searches the existing `document_chunks` table by cosine similarity. `BM25Retriever` searches the chunk text. Each branch returns up to twice `TOP_K` candidates. The ensemble merges them by chunk ID so repeated text on different pages keeps separate citations.

The agent checks the top `TOP_K` results (default 5) and keeps matches with cosine similarity of at least `MIN_SCORE` (default 0.25) or a positive BM25 score. Each API worker builds its in-memory BM25 index on the first search and refreshes it when the document count changes. Restart workers after replacing data directly in PostgreSQL without changing the document count.

Run the retrieval tests with `python -m unittest discover -s tests -v`. They use simulated database results and require no API keys.

## Evaluations

See [app/evals](app/evals/README.md) to run the labeled dataset against the indexed PDFs. Use `python -m app.evals --retrieval-only` for ranking metrics or `python -m app.evals` for the complete LangGraph and RAGAS evaluation. Evaluations run separately from the API.

## Environment setup

Copy `.env.example` to `.env`, then add your API keys and choose the LLM provider. Keep `.env` private; it contains secrets.

```powershell
Copy-Item .env.example .env
```

Build and start the API and database containers:

```powershell
docker compose up --build -d
```

## Available endpoints

| Method | Endpoint       | Purpose                                    |
| ------ | -------------- | ------------------------------------------ |
| `POST` | `/documents`   | Upload and index a PDF document            |
| `POST` | `/ask`         | Ask a question and receive an SSE response |
| `GET`  | `/health`      | Check API and vector database health       |
| `GET`  | `/`            | Get basic service information              |
| `WS`   | `/ws/progress` | Receive live agent progress updates        |
| `GET`  | `/docs`        | Open interactive API documentation         |
