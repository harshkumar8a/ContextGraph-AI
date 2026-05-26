# ContextGraph AI

## Enterprise-Grade Retrieval-Augmented Generation (RAG) System

ContextGraph AI is a production-style Retrieval-Augmented Generation (RAG) platform designed to provide accurate, context-aware, and grounded responses from custom document knowledge bases.

The system combines advanced retrieval strategies, graph-based orchestration, reranking pipelines, evaluation frameworks, and modern API/frontend integration to build a scalable AI-powered knowledge assistant.

The project is designed with production AI engineering principles including:

* modular architecture
* retrieval optimization
* hallucination reduction
* contextual grounding
* evaluation observability
* scalable backend orchestration

---

# 🚀 Features

## Core RAG Pipeline

* PDF ingestion pipeline
* Incremental document ingestion
* Parent-child chunking strategy
* Chroma vector database integration
* Ollama embedding models
* Metadata-aware retrieval

---

## Advanced Retrieval System

* MMR (Max Marginal Relevance) retrieval
* Cross-encoder reranking
* Threshold-based filtering
* Context-aware retrieval
* Retrieval score tracking
* Source citation support

---

## LangGraph Workflow Orchestration

* Stateful graph-based RAG workflow
* Modular retrieval and generation nodes
* Context construction pipeline
* Extensible graph architecture

---

## API & Frontend

* FastAPI backend
* REST API endpoints
* Streamlit frontend interface
* Interactive RAG chatbot UI
* Swagger API documentation

---

## Evaluation & Observability

* LangSmith tracing integration
* Hallucination evaluation
* Faithfulness scoring
* Context relevancy evaluation
* Context recall evaluation
* Latency tracking
* CSV evaluation reporting

---

# 🏗️ Project Architecture

```text
User Query
    ↓
FastAPI Backend
    ↓
LangGraph Workflow
    ↓
Retriever
    ↓
Cross-Encoder Reranker
    ↓
Context Builder
    ↓
LLM Generation
    ↓
Evaluation Pipeline
    ↓
Final Response + Citations
```

---

# 📂 Project Structure

```text
ContextGraph-AI/
│
├── backend/
│   ├── api/
│   │   ├── main.py
│   │   ├── routes.py
│   │   └── schemas.py
│   │
│   ├── constants/
│   │   └── constant.py
│   │
│   ├── evaluation/
│   │   ├── eval_metrics.py
│   │   └── gold_dataset.json
│   │
│   ├── generation/
│   │   └── rag_chain.py
│   │
│   ├── graph/
│   │   ├── graph_builder.py
│   │   ├── nodes.py
│   │   └── state.py
│   │
│   ├── ingestion/
│   │   |── ingestion.py
│   │
│   ├── prompts/
│   │   └── rag_prompt.py
│   │
│   ├── retrieval/
│   │   ├── retriever.py
│   │
│   ├── testing/
│   │   ├── test_rag.py
│   │   ├── test_retrieval.py
│   │   └── test_langgraph.py
│   │
│   └── utils/
│       ├── citation_formatter.py
│       └── context_builder.py
│
├── chroma_db/
│
├── documents/
│
├── frontend/
│   └── app.py
│
├── .env
├── README.md
└── pyproject.toml
```

---

# ⚙️ Tech Stack

| Category           | Technology         |
| ------------------ | ------------------ |
| LLM Orchestration  | LangGraph          |
| Framework          | LangChain          |
| Backend API        | FastAPI            |
| Frontend           | Streamlit          |
| Vector Database    | ChromaDB           |
| Embedding Model    | Ollama Embeddings  |
| LLM Serving        | Ollama             |
| Evaluation         | DeepEval           |
| Observability      | LangSmith          |
| Retrieval Strategy | Parent-Child + MMR |
| Reranking          | Cross Encoder      |

---

# 🔧 Installation & Setup

## 1. Clone Repository

```bash
git clone https://github.com/your-username/contextgraph-ai.git

cd contextgraph-ai
```

---

## 2. Create Virtual Environment

```bash
uv venv

source .venv/bin/activate
```

Windows:

```bash
.venv/Scripts/activate
```

---

## 3. Install Dependencies

```bash
uv sync
```

---

## 4. Install Ollama

Download and install:

https://ollama.com

---

## 5. Pull Required Models

```bash
ollama pull qwen2.5:3b

ollama pull nomic-embed-text
```

---

## 6. Configure Environment Variables

Create `.env`

```env
BASE_URL=http://localhost:11434

LLM_MODEL=qwen2.5:3b

EMBED_MODEL=nomic-embed-text

CHROMA_PERSIST_DIR=./chroma_db

CHROMA_COLLECTION_NAME=contextgraph

LANGCHAIN_TRACING_V2=true

LANGCHAIN_API_KEY=YOUR_LANGSMITH_API_KEY

LANGCHAIN_PROJECT=contextgraph-ai
```

---

# 📥 Ingest Documents

Place PDFs inside:

```text
data/
```

Run ingestion:

```bash
uv run python -m backend.ingestion.parent_child_ingestion
```

---

# ▶️ Run FastAPI Backend

```bash
uv run uvicorn backend.api.main:app --reload
```

Swagger Docs:

```text
http://127.0.0.1:8000/docs
```

---

# 🖥️ Run Streamlit Frontend

```bash
uv run streamlit run frontend/app.py
```

---

# 📊 Run Evaluation Metrics

```bash
uv run python -m backend.evaluation.eval_metrics
```

This evaluates:

* Hallucination score
* Faithfulness
* Context recall
* Context relevancy
* Latency

---

# 🧠 Retrieval Strategy

ContextGraph AI uses a multi-stage retrieval pipeline:

1. Parent-child chunking
2. MMR retrieval
3. Cross-encoder reranking
4. Threshold filtering
5. Context grounding

This architecture significantly improves:

* retrieval quality
* contextual coherence
* hallucination reduction

---

# 📈 Evaluation Metrics

The project integrates DeepEval and LangSmith for observability and evaluation.

Metrics include:

* HallucinationMetric
* FaithfulnessMetric
* ContextualRecallMetric
* ContextualRelevancyMetric
* Latency tracking

---

# 🔍 Example Workflow

```text
User Question
    ↓
Retriever
    ↓
Reranker
    ↓
Context Builder
    ↓
LangGraph Workflow
    ↓
LLM Generation
    ↓
Evaluation Pipeline
    ↓
Final Response
```

---

# 🚧 Challenges Faced

## 1. Retrieval Quality Optimization

Initial flat chunking produced fragmented retrieval results and weak contextual grounding.

### Solution

Implemented parent-child chunking with reranking pipelines.

---

## 2. Hallucination Reduction

LLM responses occasionally generated unsupported information.

### Solution

Implemented:

* grounding prompts
* score thresholding
* evaluation metrics
* contextual filtering

---

## 3. Latency Optimization

Local LLM inference introduced high response latency.

### Solution

Optimized:

* chunk sizes
* reranker candidate count
* retrieval pipeline
* lightweight LLM models

---

## 4. Context Coherence

Small chunks reduced semantic continuity.

### Solution

Implemented parent-child retrieval architecture.

---

# 🔮 Future Enhancements

* Hybrid Retrieval (BM25 + Vector Search)
* Query Rewriting
* Multi-Query Retrieval
* Redis-based memory
* Streaming token responses
* Multi-user chat sessions
* Authentication & RBAC
* Kubernetes deployment
* GPU inference optimization
* GraphRAG integration
* Agentic retrieval workflows

---

# 📌 Key Learnings

This project provided practical experience in:

* production RAG engineering
* retrieval optimization
* evaluation systems
* graph-based AI orchestration
* AI backend architecture
* observability pipelines
* hallucination mitigation

---

# 🤝 Contributing

Contributions, improvements, and suggestions are welcome.

Feel free to open issues or submit pull requests.

---


# 👨‍💻 Author

Developed by [Harsh Kumar] 

**LinkedIn**: [Link](https://www.linkedin.com/in/harshkumar-8h/)

AI Engineer | Generative AI | RAG Systems | LLM Applications
