# Agentic AI for Template-Sparse RNA 3D Structure Prediction

> **Current authoritative scope:** `Final Agentic Proposal.pdf`. This is an Agentic AI course semester project, not the full FYP. The deliverable is a leakage-aware comparative benchmarking system built around pretrained prediction models; large-model training is optional and outside the required course implementation.

> **Implementation status (December 2026):** Local PDF RAG and paper-upload retrieval were removed from the active semester-project implementation because the demo workflow is grounded in persisted prediction/evaluation evidence. The RAG sections below are historical planning notes only and are not part of the runnable system.

## 1. Project Overview

### 1.1 Project Name
**RNA-Agent: Agentic AI Research & Experiment Assistant for RNA 3D Structure Prediction**

### 1.2 Context
This project is being developed for an **Agentic AI course** and is intentionally aligned with the developer's **Final Year Project (FYP)** on **RNA 3D Structure Prediction for Template-Sparse RNA Sequences**.

The goal is to build a genuinely agentic system that can help with:

- Literature research
- RNA structure/database exploration
- Paper understanding and comparison
- Retrieval-Augmented Generation (RAG) over uploaded papers
- Experiment planning
- Model execution orchestration
- Evaluation and comparison of RNA 3D predictions
- Tracking research history and experiment results

The system should not behave like a simple chatbot. It must use an **agentic loop**:

> Perceive → Reason → Act → Observe → Repeat → Answer

The agent should autonomously decide which tools or specialist agents to use depending on the user's task.

---

## 2. Core Objective

Build a **zero-cost, locally runnable, multi-agent AI research assistant** specifically for RNA structure prediction.

The assistant should be able to receive natural-language requests such as:

- "Find recent papers about DRfold for RNA 3D structure prediction."
- "Compare NuFold and DeepFoldRNA for template-sparse RNA."
- "Search PDB for structures similar to this RNA sequence."
- "Read these uploaded papers and tell me which model is most suitable for our FYP."
- "What limitations are reported for trRosettaRNA2?"
- "Run DRfold on this RNA sequence."
- "Compare the latest experiment against our baseline score."
- "Which model has performed best across our experiments?"

The system should autonomously route each request to the correct workflow.

---

## 3. Zero-Cost Requirement

This is a **hard project constraint**.

The entire software stack must be usable without spending money.

### Mandatory rules

- No paid APIs.
- No paid cloud hosting dependency.
- No API that requires billing credentials.
- No OpenAI paid API dependency.
- No Pinecone paid dependency.
- No AWS/Azure/GCP requirement.
- No paid GPU requirement.
- All embeddings must be generated locally.
- The application must run locally on Linux.
- The project should use free/public API access whenever external services are required.
- If an external API introduces paid-only access later, provide a free/local fallback.

### Intended zero-cost components

| Purpose | Technology | Cost Strategy |
|---|---|---|
| LLM | Groq Free Tier | Free tier only |
| Agent orchestration | LangGraph | Open source |
| Backend | FastAPI | Open source |
| Frontend | Streamlit | Open source |
| Literature | Semantic Scholar API | Free/public access |
| Biomedical literature | PubMed / NCBI E-Utilities | Free/public access |
| RNA structures | RCSB PDB API | Free/public access |
| PDF parsing | PyMuPDF | Local/open source |
| Embeddings | sentence-transformers | Local/open source |
| Vector database | ChromaDB | Local/open source |
| Structured DB | SQLite | Local/open source |
| Model execution | Python/subprocess/Docker | Local |
| Containers | Docker | Local/community edition |

---

## 4. Primary Project Scope

The project should be implemented in phases, but the repository architecture should support the full target system from the beginning.

### Phase 1 — Core Research Agent

Implement:

- Groq-based LLM reasoning
- LangGraph workflow
- Supervisor agent
- Semantic Scholar tool
- PubMed tool
- Research response synthesis
- Basic logging

### Phase 2 — Local Paper RAG

Implement:

- PDF upload
- Text extraction
- Chunking
- Local embeddings
- ChromaDB indexing
- Semantic retrieval
- Paper-aware answers
- Source metadata and citations

### Phase 3 — RNA/PDB Agent

Implement:

- RNA sequence input
- RCSB PDB search
- Similar structure lookup
- Structure metadata retrieval
- Template availability assessment
- Sequence similarity result summarization

### Phase 4 — Experiment Agent

Implement:

- Model runner abstraction
- Docker/subprocess execution
- Standardized experiment configuration
- Output tracking
- Failure capture
- Retry logic
- Result persistence

### Phase 5 — Evaluation Agent

Implement:

- Ground-truth vs predicted structure comparison
- Metrics abstraction
- Score storage
- Model comparison
- Experiment leaderboard

---

## 5. Non-Goals for the Initial Version

The first complete course version does **not** need to:

- Train large RNA models from scratch.
- Fine-tune very large foundation models.
- Replace specialist molecular biology software.
- Guarantee scientific correctness without human verification.
- Automatically publish papers.
- Automatically submit jobs to paid cloud GPUs.
- Depend on web scraping where official APIs exist.

These can be future extensions.

---

## 6. High-Level Architecture

```text
                         USER
                          │
                          ▼
                    Streamlit UI
                          │
                          ▼
                     FastAPI API
                          │
                          ▼
                  LangGraph Runtime
                          │
                          ▼
                 Supervisor Agent
                          │
          ┌───────────────┼────────────────┐
          │               │                │
          ▼               ▼                ▼
   Literature Agent    PDB Agent       Local RAG Agent
          │               │                │
   ┌──────┴─────┐         │         ┌──────┴─────────┐
   │            │         │         │                │
Semantic     PubMed      RCSB     PyMuPDF      ChromaDB
Scholar     E-Utils      PDB      + local      + local
                                 embeddings    retrieval
          │               │                │
          └───────────────┼────────────────┘
                          │
                          ▼
                  Experiment Agent
                          │
                          ▼
            Local Python / Docker Models
                          │
                          ▼
                   Evaluation Agent
                          │
                          ▼
                       SQLite
                          │
                          ▼
                    Final Response
```

---

## 7. Agent Design

The system should use multiple specialist agents under a supervisor.

### 7.1 Supervisor Agent

Responsibilities:

- Interpret the user's intent.
- Decide which agent(s) are needed.
- Maintain workflow state.
- Route tasks to specialists.
- Determine whether enough evidence has been gathered.
- Request additional tool usage if evidence is weak.
- Merge outputs from multiple agents.
- Prevent unnecessary tool calls.
- Produce the final response.

Example routing:

| User Intent | Route |
|---|---|
| Find papers | Literature Agent |
| Compare published methods | Literature Agent + RAG Agent |
| Search similar RNA structures | PDB Agent |
| Ask question about uploaded paper | RAG Agent |
| Run model | Experiment Agent |
| Compare experimental predictions | Evaluation Agent |
| Compare publication claims to local experiments | Literature + Evaluation |

The supervisor should expose clear routing decisions in debug/development mode.

---

### 7.2 Literature Research Agent

Responsibilities:

- Search Semantic Scholar.
- Search PubMed.
- Deduplicate papers.
- Rank by relevance.
- Extract paper metadata.
- Identify likely primary papers.
- Compare methods.
- Identify limitations.
- Identify datasets and metrics.
- Identify dependencies such as templates, MSA, secondary structure, etc.
- Return structured evidence to the supervisor.

Expected extracted fields:

```json
{
  "title": "",
  "authors": [],
  "year": null,
  "venue": "",
  "doi": "",
  "url": "",
  "abstract": "",
  "citation_count": null,
  "open_access_pdf": "",
  "method": "",
  "inputs": [],
  "template_dependency": "unknown|none|optional|required",
  "msa_dependency": "unknown|none|optional|required",
  "secondary_structure_dependency": "unknown|none|optional|required",
  "datasets": [],
  "metrics": [],
  "reported_results": [],
  "limitations": [],
  "fyp_relevance": ""
}
```

---

### 7.3 PDB / RNA Structure Agent

Responsibilities:

- Validate RNA sequences.
- Query RCSB PDB.
- Search for related sequences/structures.
- Retrieve PDB metadata.
- Collect structure identifiers.
- Summarize similarity.
- Estimate whether template availability appears strong or sparse.
- Return candidate templates.

Important note:

The agent should **not claim scientific certainty** based only on one similarity threshold. It should clearly state the basis of its assessment.

Possible result structure:

```json
{
  "query_sequence_length": 0,
  "matches": [
    {
      "pdb_id": "",
      "identity": null,
      "score": null,
      "organism": "",
      "method": "",
      "resolution": null,
      "release_date": ""
    }
  ],
  "template_availability": "high|medium|low|unknown",
  "reasoning_summary": ""
}
```

---

### 7.4 Local RAG Agent

Responsibilities:

- Ingest uploaded PDF papers.
- Extract text using PyMuPDF.
- Split into chunks.
- Generate local embeddings.
- Store embeddings in ChromaDB.
- Retrieve relevant chunks.
- Answer questions from local paper evidence.
- Preserve source metadata.
- Return document title, page, and chunk references where possible.

Recommended local embedding model:

- `sentence-transformers/all-MiniLM-L6-v2`

Alternative free local models may be configured through environment variables.

No paid embedding API should be required.

---

### 7.5 Experiment Agent

Responsibilities:

- Receive model + input sequence + optional config.
- Validate prerequisites.
- Prepare model-specific inputs.
- Run model locally through a runner abstraction.
- Prefer Docker isolation for models with complex environments.
- Capture stdout/stderr.
- Capture execution time.
- Capture exit code.
- Save output files.
- Register experiment in SQLite.
- Retry only when appropriate.
- Never silently modify scientific parameters without recording changes.

Initial model adapters can be placeholders/stubs if the model itself is not installed yet, but the architecture must support real execution later.

Recommended adapters:

- DRfold
- NuFold
- DeepFoldRNA
- trRosettaRNA2
- RibonanzaNet (where useful, e.g. 2D predictions/features)

Each adapter should implement the same interface.

Example interface:

```python
class ModelRunner(Protocol):
    name: str

    def validate_environment(self) -> ValidationResult:
        ...

    def prepare_input(self, sequence: str, config: dict) -> PreparedInput:
        ...

    def run(self, prepared_input: PreparedInput) -> RunResult:
        ...

    def collect_outputs(self, run_result: RunResult) -> ModelOutput:
        ...
```

---

### 7.6 Evaluation Agent

Responsibilities:

- Compare predicted vs ground-truth structure where available.
- Compute supported metrics.
- Persist metrics.
- Compare experiments.
- Generate summary tables.
- Avoid comparing incompatible metrics as if they are identical.

Potential metrics abstraction:

- RMSD
- TM-score where scientifically appropriate
- lDDT where supported/appropriate
- FYP-specific score used by the senior baseline

Metric support should be modular.

---

## 8. Agentic Loop Requirements

The application must demonstrate actual agent behavior.

The internal workflow should reflect:

```text
PERCEIVE
  ↓
REASON
  ↓
SELECT ACTION / TOOL
  ↓
EXECUTE TOOL
  ↓
OBSERVE RESULT
  ↓
UPDATE STATE
  ↓
ENOUGH INFORMATION?
  ├── NO → REASON AGAIN
  └── YES → SYNTHESIZE FINAL ANSWER
```

In development/debug mode, record:

- selected agent
- selected tool
- tool arguments (excluding secrets)
- observation summary
- state transitions
- retries
- errors

Do not expose hidden chain-of-thought. Log only concise operational summaries such as:

- `Routing to LiteratureAgent`
- `Calling semantic_scholar_search for query=...`
- `5 papers returned, 3 retained after deduplication`

---

## 9. Technology Stack

### Language

- Python 3.11+ recommended

### Core Frameworks

- LangGraph
- LangChain utilities only where useful
- FastAPI
- Streamlit
- Pydantic

### LLM

- Groq API free tier
- Use `langchain-groq` or official `groq` SDK

The model name must be configurable via `.env`.

Do not hardcode a specific model that may later be removed.

### Research APIs

- Semantic Scholar Academic Graph API
- PubMed / NCBI E-Utilities
- RCSB PDB Search/Data APIs

### RAG

- PyMuPDF
- sentence-transformers
- ChromaDB

### Persistence

- SQLite
- SQLAlchemy recommended

### Experiments

- subprocess
- Docker CLI or Docker SDK for Python

### Utilities

- httpx
- tenacity
- python-dotenv
- pandas
- numpy
- biopython

---

## 10. Environment Variables

Provide `.env.example`.

```env
# LLM
GROQ_API_KEY=
GROQ_MODEL=

# Semantic Scholar
SEMANTIC_SCHOLAR_API_KEY=

# NCBI
NCBI_API_KEY=
NCBI_EMAIL=
NCBI_TOOL_NAME=rna-agent

# Application
APP_ENV=development
LOG_LEVEL=INFO
DEBUG_AGENT=false

# Storage
DATABASE_URL=sqlite:///./data/rna_agent.db
CHROMA_DIR=./data/chroma
PAPER_DIR=./data/papers
EXPERIMENT_DIR=./data/experiments

# Embeddings
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Optional behavior
MAX_AGENT_STEPS=8
HTTP_TIMEOUT_SECONDS=30
MAX_API_RETRIES=3
```

Do not commit `.env`.

---

## 11. Repository Structure

Codex should create the repository roughly as follows:

```text
rna-agent/
│
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── config.py
│   ├── dependencies.py
│   └── logging_config.py
│
├── ui/
│   ├── streamlit_app.py
│   ├── components/
│   └── pages/
│
├── agents/
│   ├── __init__.py
│   ├── supervisor.py
│   ├── literature_agent.py
│   ├── pdb_agent.py
│   ├── rag_agent.py
│   ├── experiment_agent.py
│   ├── evaluation_agent.py
│   └── prompts.py
│
├── graph/
│   ├── __init__.py
│   ├── state.py
│   ├── nodes.py
│   ├── routing.py
│   └── workflow.py
│
├── tools/
│   ├── __init__.py
│   ├── semantic_scholar.py
│   ├── pubmed.py
│   ├── rcsb.py
│   ├── pdf_reader.py
│   ├── local_retrieval.py
│   ├── database_tools.py
│   ├── experiment_tools.py
│   └── evaluation_tools.py
│
├── rag/
│   ├── __init__.py
│   ├── chunking.py
│   ├── embeddings.py
│   ├── ingestion.py
│   ├── vector_store.py
│   └── retriever.py
│
├── experiments/
│   ├── __init__.py
│   ├── base.py
│   ├── registry.py
│   ├── runners/
│   │   ├── drfold.py
│   │   ├── nufold.py
│   │   ├── deepfoldrna.py
│   │   ├── trrosettarna2.py
│   │   └── ribonanzanet.py
│   └── docker/
│       └── README.md
│
├── evaluation/
│   ├── __init__.py
│   ├── metrics.py
│   ├── structure_io.py
│   └── comparator.py
│
├── database/
│   ├── __init__.py
│   ├── session.py
│   ├── models.py
│   ├── schemas.py
│   └── crud.py
│
├── data/
│   ├── papers/
│   ├── chroma/
│   ├── experiments/
│   ├── sequences/
│   └── .gitkeep
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── fixtures/
│   └── test_workflow.py
│
├── scripts/
│   ├── init_db.py
│   ├── ingest_papers.py
│   └── health_check.py
│
├── docs/
│   ├── architecture.md
│   ├── api.md
│   ├── agents.md
│   └── demo.md
│
├── .env.example
├── .gitignore
├── requirements.txt
├── pyproject.toml
├── docker-compose.yml
├── README.md
└── plan.md
```

---

## 12. Core Data Models

### User Query

```python
class UserQuery(BaseModel):
    message: str
    session_id: str | None = None
```

### Agent State

```python
class AgentState(TypedDict):
    messages: list
    user_query: str
    intent: str | None
    selected_agents: list[str]
    tool_results: list[dict]
    retrieved_chunks: list[dict]
    papers: list[dict]
    pdb_results: list[dict]
    experiment_results: list[dict]
    evaluation_results: list[dict]
    final_answer: str | None
    step_count: int
    errors: list[str]
```

### Paper

Store:

- id
- external source
- external paper ID
- title
- authors
- year
- doi
- url
- abstract
- citation count
- local PDF path
- created_at

### Experiment

Store:

- id
- name
- model
- sequence
- input metadata
- config JSON
- start time
- end time
- runtime
- status
- output path
- stderr path
- exit code
- notes

### Evaluation

Store:

- id
- experiment_id
- metric name
- metric value
- ground truth path
- created_at

---

## 13. External Tool Specifications

### 13.1 Semantic Scholar Search Tool

Function:

```python
search_semantic_scholar(
    query: str,
    limit: int = 10,
    year_from: int | None = None,
    year_to: int | None = None,
) -> list[PaperResult]
```

Requirements:

- Use official API.
- Request only needed fields.
- Timeout handling.
- Retry on transient failure.
- Respect rate limits.
- Normalize results.
- Never expose API key.

---

### 13.2 PubMed Search Tool

Functions:

```python
search_pubmed(query: str, limit: int = 10) -> list[PubMedResult]
fetch_pubmed_details(pmids: list[str]) -> list[PubMedArticle]
```

Requirements:

- Use NCBI E-Utilities.
- Include tool/email metadata when configured.
- Respect rate limits.
- Parse XML/JSON robustly.

---

### 13.3 RCSB PDB Search Tool

Functions:

```python
search_pdb_by_sequence(
    sequence: str,
    identity_cutoff: float | None = None,
    limit: int = 20,
) -> list[PDBMatch]

get_pdb_metadata(pdb_id: str) -> PDBMetadata
```

Requirements:

- Validate RNA characters.
- Normalize uppercase sequence.
- Reject clearly invalid input.
- Return structured match information.
- Cache repeated metadata calls where practical.

---

### 13.4 Local Paper Search Tool

```python
search_local_papers(
    query: str,
    top_k: int = 5,
    document_ids: list[str] | None = None,
) -> list[RetrievedChunk]
```

Each chunk should include:

- text
- document_id
- document title
- page if available
- chunk index
- similarity score

---

### 13.5 Experiment Tools

```python
list_available_models() -> list[ModelStatus]
validate_model(model_name: str) -> ValidationResult
run_model(model_name: str, sequence: str, config: dict) -> ExperimentResult
get_experiment(experiment_id: int) -> ExperimentResult
list_experiments(limit: int = 50) -> list[ExperimentResult]
```

---

## 14. LangGraph Workflow

Recommended nodes:

```text
START
  ↓
classify_intent
  ↓
supervisor_router
  ├─→ literature_node
  ├─→ rag_node
  ├─→ pdb_node
  ├─→ experiment_node
  ├─→ evaluation_node
  └─→ synthesis_node

Specialist nodes may route back to supervisor_router.

supervisor_router
  ↓
check_completion
  ├─ not enough evidence → specialist/tool
  └─ enough evidence → synthesis_node

synthesis_node
  ↓
END
```

Hard stop:

- `MAX_AGENT_STEPS`

If maximum steps are reached, synthesize the best answer possible with a warning that the workflow stopped due to the configured limit.

---

## 15. Intent Categories

At minimum:

```text
literature_search
paper_comparison
local_document_question
pdb_search
rna_template_assessment
experiment_run
experiment_status
evaluation
experiment_comparison
mixed_research_and_experiment
general_rna_question
unknown
```

The classifier may be LLM-based or hybrid rule + LLM.

Prefer deterministic rules for obvious commands such as `run`, `experiment`, or explicit PDB IDs.

---

## 16. Prompts

Create prompts in `agents/prompts.py` and keep them versioned.

### Supervisor System Prompt Requirements

The supervisor should:

- Be an RNA structure prediction research assistant.
- Use tools instead of guessing external facts.
- Prefer local uploaded evidence when the question explicitly concerns uploaded papers.
- Search the literature when current research is needed.
- Use PDB tools for structure/template questions.
- Use experiment tools only when execution is requested.
- Never fabricate experiment results.
- Never fabricate paper citations.
- Distinguish evidence from inference.
- Keep conclusions conservative when scientific evidence is incomplete.

### Literature Agent Prompt Requirements

The literature agent should:

- Focus on primary sources.
- Prefer original method papers.
- Extract architecture, input requirements, training/evaluation data, metrics, results, limitations, code availability, and FYP relevance.
- Never infer "better" from citation count alone.

### PDB Agent Prompt Requirements

The PDB agent should:

- Explain what evidence was used for template availability.
- Avoid claiming template-sparse status as absolute unless the project defines a formal threshold.

---

## 17. Frontend Requirements

Use Streamlit.

### Main Chat Page

Components:

- Chat history
- Text query box
- Optional RNA sequence box
- Send button
- Display agent/tool activity in collapsible debug section
- Display citations/source cards

### Papers Page

- Upload PDF
- List ingested PDFs
- Delete/re-index local paper
- Show metadata

### PDB Search Page

- RNA sequence input
- Search button
- Similar structure results table
- PDB IDs
- similarity score/identity if available
- metadata

### Experiments Page

- Sequence input
- Select model
- Config JSON or controlled fields
- Run experiment
- View status
- View stdout/stderr summary
- Output path

### Evaluation Page

- Select experiment
- Select ground truth
- Compute metric(s)
- Display result table

### History Page

- Previous research queries
- Previous experiments
- Previous evaluations

---

## 18. Backend API Requirements

FastAPI routes may include:

```text
GET  /health
POST /chat
POST /papers/upload
GET  /papers
DELETE /papers/{id}
POST /papers/{id}/reindex
POST /pdb/search
GET  /pdb/{pdb_id}
GET  /models
POST /experiments
GET  /experiments
GET  /experiments/{id}
POST /evaluations
GET  /evaluations
```

Use Pydantic request/response models.

Return meaningful HTTP errors.

---

## 19. PDF Ingestion Pipeline

```text
PDF upload
   ↓
validate extension and MIME
   ↓
save locally
   ↓
PyMuPDF extraction
   ↓
page-aware text
   ↓
clean text
   ↓
chunk text
   ↓
local embedding model
   ↓
ChromaDB
   ↓
store document metadata in SQLite
```

Chunking defaults:

- 700–1200 characters or token-aware equivalent
- 10–20% overlap
- preserve page metadata

Make chunk size configurable.

---

## 20. Retrieval Strategy

For local document questions:

1. Embed query.
2. Retrieve top-k chunks.
3. Optionally rerank using lightweight logic or LLM.
4. Provide chunks to LLM.
5. Require source-aware answer.
6. If evidence is insufficient, state that clearly.

No answer should claim a paper says something unless retrieved evidence supports it.

---

## 21. API Reliability and Rate Limits

Implement shared HTTP client behavior.

Requirements:

- `httpx.AsyncClient`
- configurable timeout
- exponential backoff
- retry transient 429/5xx
- do not retry invalid 4xx requests
- obey `Retry-After` where present
- cache safe repeated calls where possible
- log API failures

Use `tenacity` or equivalent.

---

## 22. Caching

Implement simple local caching for:

- Semantic Scholar searches
- PubMed metadata
- PDB metadata

Suggested strategy:

- SQLite cache table or file-based JSON cache
- TTL configurable

Do not cache user secrets.

---

## 23. Security

Mandatory:

- Store secrets only in `.env`.
- Never log API keys.
- Sanitize filenames.
- Restrict uploaded files to PDF.
- Limit maximum upload size.
- Do not execute shell commands constructed directly from user text.
- Use safe argument arrays with `subprocess.run`.
- For Docker, use allowlisted images/commands.
- Validate RNA sequences before passing to tools.
- Prevent path traversal.
- Never allow arbitrary host shell execution from the LLM.

The experiment agent must only call **pre-registered model runners**.

---

## 24. Scientific Safety / Accuracy Rules

The system should clearly distinguish:

- paper-reported fact
- database result
- local experiment result
- model inference/recommendation

Never fabricate:

- benchmark scores
- citations
- PDB IDs
- experiment outputs
- model support

Use language such as:

- "The paper reports..."
- "The PDB search returned..."
- "Our local experiment produced..."
- "Based on these results, the system recommends..."

---

## 25. Error Handling

The UI should show useful errors such as:

- Groq free-tier rate limit reached
- Semantic Scholar unavailable
- PubMed unavailable
- PDB search failed
- malformed RNA sequence
- PDF extraction failed
- embedding model unavailable
- ChromaDB not initialized
- Docker not installed
- model runner not configured
- experiment failed
- ground truth missing

Never crash the whole application due to one tool failure.

The supervisor should be able to return a partial answer when one source is unavailable.

---

## 26. Logging / Observability

Use Python `logging`.

Log:

- timestamp
- request/session ID
- agent node
- tool name
- duration
- status
- retry count
- high-level result count
- exception details

Do not log:

- API keys
- full sensitive environment values

Optional local observability page:

- latest tool calls
- average latency
- failures by tool

No paid observability service.

---

## 27. Testing Strategy

### Unit Tests

Test:

- sequence validation
- paper normalization
- PubMed parsing
- Semantic Scholar parsing
- PDB response parsing
- chunking
- embeddings wrapper
- DB CRUD
- routing rules
- model runner registry

### Integration Tests

Test:

- research query → literature tool → synthesis
- PDF upload → ingestion → retrieval
- RNA sequence → PDB search
- mock experiment → DB result
- evaluation → DB result

### Mock External APIs

Do not make every test depend on internet connectivity.

Use fixtures/mocked API responses.

### End-to-End Smoke Test

Example:

```text
User: Compare DRfold and NuFold for template-sparse RNA.

Expected:
- supervisor routes to literature
- searches sources
- returns structured comparison
- explicitly discusses suitability
- includes evidence/source metadata
```

---

## 28. Acceptance Criteria

The project is considered functional when all of the following work:

### Core Agent

- User can ask a research question.
- Supervisor autonomously selects a tool/agent.
- At least one external tool is called.
- Observation is incorporated into final answer.

### Literature

- Search Semantic Scholar.
- Search PubMed.
- Merge and deduplicate results.
- Produce a useful research comparison.

### RAG

- Upload a PDF.
- Index it locally.
- Ask a question about the paper.
- Receive answer based on retrieved chunks.

### PDB

- Submit a valid RNA sequence.
- Search RCSB PDB.
- Display relevant structures/metadata.

### Persistence

- Save papers.
- Save research history.
- Save experiment records.

### Zero Cost

- Application starts without paid services.
- No billing credentials required.
- Embeddings run locally.

### Agentic Behavior

- Workflow supports more than one reasoning/tool step.
- Supervisor can route back for additional evidence.
- Max-step guard prevents infinite loops.

---

## 29. Demo Scenarios for Agentic AI Course

### Demo 1 — Literature Agent

Prompt:

> Find and compare DRfold, NuFold, and DeepFoldRNA for RNA 3D structure prediction. Focus on input requirements, template dependency, reported strengths, and limitations.

Expected behavior:

```text
Supervisor
  ↓
Literature search
  ↓
Semantic Scholar + PubMed
  ↓
Deduplicate
  ↓
Extract evidence
  ↓
Compare
  ↓
Answer
```

### Demo 2 — RAG

Upload a paper and ask:

> According to this paper, why does the method perform poorly when good templates are unavailable?

Expected:

- search local document
- retrieve relevant chunks
- answer from evidence

### Demo 3 — PDB Agent

Prompt:

> Search for structures similar to this RNA sequence and tell me whether it appears template-rich or template-sparse.

Expected:

- validate sequence
- call PDB search
- retrieve metadata
- summarize evidence

### Demo 4 — Multi-Agent

Prompt:

> Investigate whether DRfold is suitable for this RNA sequence. Check published evidence and also search PDB for available templates.

Expected:

```text
Supervisor
  ├─ Literature Agent
  └─ PDB Agent
       ↓
Merge evidence
       ↓
Recommendation
```

This is the strongest demonstration of true agentic behavior.

---

## 30. FYP-Oriented Use Cases

The same project should help with the actual RNA FYP.

Examples:

- Literature review automation
- Method comparison
- Finding research gaps
- Checking whether approaches require templates
- Checking whether approaches require MSA
- Locating existing RNA structures
- Finding candidate templates
- Tracking model experiments
- Comparing against the senior TBM baseline
- Recording benchmark performance
- Identifying which models deserve further testing
- Generating experiment summaries for reports

---

## 31. FYP-Specific Knowledge the Application Should Support

The design should be generic, but initial examples/configuration should include:

- RibonanzaNet
- DRfold
- NuFold
- DeepFoldRNA
- trRosettaRNA2
- RNAPro where relevant
- template-based vs template-free/de novo methods
- RNA secondary structure as an optional intermediate representation
- sequence similarity
- PDB template availability
- MSA requirement
- structure prediction evaluation

Do not hardcode conclusions about which model is best.

The research evidence and experiments should drive conclusions.

---

## 32. Experiment Runner Architecture

Do not tightly couple the application to one RNA model.

Use registry pattern:

```python
RUNNERS = {
    "drfold": DRfoldRunner(),
    "nufold": NuFoldRunner(),
    "deepfoldrna": DeepFoldRNARunner(),
    "trrosettarna2": TrRosettaRNA2Runner(),
    "ribonanzanet": RibonanzaNetRunner(),
}
```

Each runner should expose:

- installed/not installed
- environment validation
- required files
- command generation
- output collection
- expected output format

If a runner is not installed, UI should show:

> Model adapter available, runtime not configured.

This lets Codex implement the architecture even before every external research model is installed.

---

## 33. Docker Strategy

Prefer one model environment per image where practical.

Conceptually:

```text
rna-agent
  │
  ├── drfold image
  ├── nufold image
  ├── deepfoldrna image
  └── other model image
```

Do not force all RNA models into one Python environment.

Create `experiments/docker/README.md` describing how model-specific containers should be integrated.

Initial course version may include mock runner containers/scripts.

---

## 34. Database Schema

Recommended tables:

### sessions

- id
- created_at
- updated_at

### messages

- id
- session_id
- role
- content
- created_at

### papers

- id
- source
- external_id
- title
- authors_json
- year
- doi
- url
- abstract
- local_path
- created_at

### documents

- id
- paper_id nullable
- filename
- checksum
- pages
- indexed_at

### research_queries

- id
- session_id
- query
- intent
- response
- created_at

### experiments

- id
- name
- model
- sequence
- config_json
- status
- start_time
- end_time
- runtime_seconds
- output_path
- log_path
- error_message

### evaluations

- id
- experiment_id
- metric
- value
- metadata_json
- created_at

### api_cache

- id
- provider
- cache_key
- response_json
- expires_at

---

## 35. UI Style

Keep UI professional, minimal, research-oriented.

Suggested navigation:

```text
RNA-Agent
├── Chat
├── Papers
├── PDB Search
├── Experiments
├── Evaluation
└── History
```

Use:

- clean tables
- expandable source details
- badges for agent/tool used
- success/failure statuses
- no excessive animations

---

## 36. API/Agent Response Format

For `/chat`, prefer response similar to:

```json
{
  "session_id": "...",
  "answer": "...",
  "intent": "paper_comparison",
  "agents_used": ["literature_agent"],
  "tools_used": ["semantic_scholar", "pubmed"],
  "sources": [],
  "warnings": [],
  "debug": null
}
```

When `DEBUG_AGENT=true`, `debug` may contain safe operational trace summaries.

---

## 37. Source/Citation Handling

The assistant should preserve source information.

For online literature:

- title
- author/year
- DOI if available
- URL
- source provider

For local PDFs:

- filename/title
- page number if possible
- chunk index

Final answers should include a **Sources** section when research tools were used.

Never invent references.

---

## 38. Development Mode vs Production-like Mode

### Development Mode

- debug agent trace visible
- verbose logs
- mock model runners allowed

### Production-like Local Mode

- hide detailed trace
- stable error messages
- use local SQLite/Chroma persistence
- only safe registered tools

No public internet deployment is required for the course.

---

## 39. Performance Considerations

- Load embedding model once, not per request.
- Reuse HTTP clients.
- Cache metadata.
- Avoid repeated re-indexing of unchanged PDFs using checksum.
- Limit tool result sizes.
- Limit agent steps.
- Use async FastAPI endpoints for I/O-heavy operations.
- Experiment execution may be background-like at implementation level, but the local system should expose status cleanly and must not block the UI unnecessarily.

---

## 40. Suggested Requirements

Initial `requirements.txt` may include:

```text
fastapi
uvicorn[standard]
streamlit
pydantic
pydantic-settings
python-dotenv
httpx
tenacity
langgraph
langchain-core
langchain-groq
groq
pymupdf
sentence-transformers
chromadb
sqlalchemy
alembic
biopython
pandas
numpy
python-multipart
pytest
pytest-asyncio
respx
```

Pin versions after verifying compatibility.

---

## 41. README Requirements

Codex must produce a complete README containing:

- What the project is
- Features
- Architecture diagram
- Zero-cost requirement
- Prerequisites
- Python setup
- `.env` setup
- How to get a Groq free-tier API key
- Optional Semantic Scholar API key
- Optional NCBI API key
- How to start FastAPI
- How to start Streamlit
- How to upload/index papers
- How to run tests
- How model runners work
- Current limitations
- Demo prompts

---

## 42. Local Run Instructions

Target setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/init_db.py
uvicorn app.api:app --reload
```

In another terminal:

```bash
source .venv/bin/activate
streamlit run ui/streamlit_app.py
```

---

## 43. Git Ignore Requirements

`.gitignore` must include:

```text
.env
.venv/
__pycache__/
.pytest_cache/
*.pyc
*.db
data/chroma/
data/papers/*
data/experiments/*
!data/**/.gitkeep
logs/
.DS_Store
```

Do not commit uploaded papers or model outputs by default.

---

## 44. Development Milestones

### Milestone 1 — Repository/Foundation

- folder structure
- config
- logging
- FastAPI
- Streamlit
- health endpoint
- SQLite initialization

### Milestone 2 — LLM Agent

- Groq client
- LangGraph state
- supervisor node
- simple tool calling

### Milestone 3 — Literature Tools

- Semantic Scholar
- PubMed
- deduplication
- research synthesis

### Milestone 4 — PDF RAG

- upload
- PyMuPDF
- chunking
- embeddings
- ChromaDB
- retrieval

### Milestone 5 — PDB Agent

- sequence validation
- RCSB query
- metadata
- template availability summary

### Milestone 6 — Multi-Agent Routing

- supervisor routing
- mixed workflows
- evidence merging
- step limit

### Milestone 7 — Experiment Infrastructure

- runner protocol
- registry
- mock runner
- experiment database
- UI

### Milestone 8 — Evaluation

- metric interface
- mock/basic metric integration
- comparison page

### Milestone 9 — Testing and Documentation

- unit tests
- integration tests
- README
- demo guide

---

## 45. Priority Order for Codex

Codex should implement in this order:

1. Project skeleton
2. Configuration and environment variables
3. Database
4. FastAPI health and chat endpoints
5. Groq LLM wrapper
6. LangGraph supervisor
7. Semantic Scholar tool
8. PubMed tool
9. Literature agent
10. Streamlit chat UI
11. PDF upload/ingestion
12. Local embeddings and ChromaDB
13. RAG agent
14. PDB tool
15. PDB agent
16. Multi-agent routing
17. Experiment runner abstraction
18. Mock experiment runner
19. Evaluation abstraction
20. Tests
21. Documentation

Do not start by integrating complex RNA model installations before the core agent system is stable.

---

## 46. Definition of "Done" for Course Submission

The minimum polished course submission should demonstrate:

- Multi-step LangGraph workflow
- Supervisor agent
- Literature agent
- Semantic Scholar and PubMed tools
- RAG over uploaded RNA papers
- PDB search tool/agent
- Streamlit UI
- SQLite history
- Local ChromaDB
- Local embeddings
- Zero paid APIs
- Safe error handling
- Clear agent/tool activity trace for demonstration

The Experiment/Evaluation agents may be implemented with working abstractions and at least one mock/local demo runner if full scientific model setup is too large for the course deadline.

---

## 47. Recommended Course Project Title

**RNA-Agent: An Agentic AI Research Assistant for RNA 3D Structure Prediction**

Alternative:

**RNA Research Copilot: A Multi-Agent System for Literature, Structure Search, and Experiment Assistance**

---

## 48. Future Extensions

Possible extensions after the course submission:

- Integrate real DRfold runner
- Integrate NuFold
- Integrate DeepFoldRNA
- Integrate trRosettaRNA2
- Integrate RibonanzaNet outputs into downstream experiments
- Automated benchmark pipelines
- MSA generation tools
- RNA secondary structure predictors
- Visualize PDB structures in browser
- Plot experiment comparisons
- Generate literature review drafts
- Automated experiment recommendation
- GitHub repository search for implementations
- OpenAlex integration
- Crossref DOI enrichment
- Export research reports as PDF/Markdown
- Team collaboration
- Supervisor approval workflow

---

## 49. Important Implementation Principle

The project must remain a **tool-using research agent**, not a disguised chatbot.

A user should be able to provide a goal rather than a fixed sequence of commands.

Example:

> "We are getting poor results for template-sparse RNA. Investigate three suitable methods, check whether similar structures exist in PDB, compare their requirements, and recommend the next experiment."

The application should autonomously:

1. Understand that literature research is needed.
2. Search appropriate literature APIs.
3. Recognize that PDB evidence is also needed.
4. Search for related structures when a sequence is available.
5. Compare method requirements.
6. Determine whether evidence is sufficient.
7. Produce a final evidence-backed recommendation.

That behavior is the central learning objective of the Agentic AI course project.

---

## 50. Codex Instruction Summary

### Implemented hybrid execution extension (2026-11-24)

- Local supervisor, template gate, external-feature provenance, persistence, and reporting remain authoritative.
- Kaggle prediction jobs are private, persistent, shell-free bundles that exclude ground truth.
- A prediction barrier prevents evaluation packaging until every prediction reaches a terminal state.
- Separate Kaggle evaluation jobs receive prediction/reference files and official US-align.
- Remote job IDs, parents, stages, attempts, manifests, checksums, logs, failures, and timestamps persist in SQLite.
- Status/output synchronization is restart-safe and failed attempts receive one bounded retry.
- Downloaded PDB/metric artifacts are accepted only after contract and checksum validation.
- Groq optionally interprets only persisted benchmark facts after local synchronization; deterministic Markdown/CSV remain available if it fails.
- The Streamlit benchmark workspace selects local, Kaggle, or a clearly labelled QA-only simulator backend.
- The simulator executes the same portable bundles and verifies the two-stage leakage boundary without cloud credentials.

Codex should treat this file as the **single source of truth for project implementation**.

Implementation rules:

- Build a maintainable, modular Python project.
- Favor typed code and Pydantic schemas.
- Keep agents, tools, persistence, UI, and experiment runners separated.
- Avoid giant files.
- Avoid hardcoded secrets.
- Avoid paid services.
- Include meaningful docstrings.
- Include tests.
- Include graceful fallbacks when APIs fail.
- Use official APIs instead of scraping whenever possible.
- Never allow the LLM to execute arbitrary shell commands.
- Make the core research/PDB/RAG workflow fully usable even if experiment models are not yet installed.
- Ensure the project can be demonstrated locally on a normal Linux development machine.

The final product should be both:

1. A strong **Agentic AI course project** demonstrating planning, routing, tool usage, observation, iteration, RAG, and multi-agent orchestration.
2. A practical assistant that can continue supporting the **RNA 3D Structure Prediction FYP** throughout literature review, experimentation, and evaluation.
