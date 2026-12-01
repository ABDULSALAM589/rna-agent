# RNA-Agent

RNA-Agent is an Agentic AI semester project for comparative benchmarking of RNA 3D structure predictors on template-sparse RNA sequences. It coordinates template assessment, external feature provenance, model execution, structural evaluation, and grounded reporting through one reproducible workflow.

## What it does

- Chat front door for template checks, pipeline status, and evaluation-grounded questions
- RCSB PDB sequence search with transparent template-availability triage
- Agentic benchmark workflow: Supervisor → Template Search → Feature Discovery → Experiment → Evaluation → Reporting
- External MSA, secondary-structure, and supporting-file registration with source/version/date/checksum metadata
- Allowlisted local and Kaggle model adapters; the LLM never generates model code for a sequence
- Persistent experiment logs, failure states, runtime/resource metrics, evaluation history, leaderboard, reports, and CSV exports
- RNA structure comparison using P-backbone RMSD, TM-score, local-distance/P-lDDT, GDT-TS, coverage, and sequence identity
- Cached RNA3DB demo evaluations for a fast, offline presentation mode
- Fast deterministic `mock-rna-helix` adapter for end-to-end QA

The active semester-project workflow is grounded in persisted prediction/evaluation evidence. Local PDF RAG and paper-upload retrieval are not part of the runnable system.

## Architecture

```text
User → Streamlit → FastAPI → LangGraph supervisor
                              ├─ template/PDB search
                              ├─ feature provenance
                              ├─ experiment/model runner
                              ├─ evaluation and metrics
                              └─ grounded report/Chat answer

Remote mode:
local supervisor → private Kaggle prediction kernel
                 → prediction barrier
                 → separate private evaluation kernel
                 → checksum-validated metrics and local report
```

## Requirements

- Python 3.11 or newer
- Internet access for RCSB searches and optional Groq/Kaggle services
- No GPU is required for the mock QA workflow
- Scientific predictors require their separately configured local/Kaggle runtimes

## Clone and install

```bash
git clone https://github.com/ABDULSALAM589/rna-agent.git
cd rna-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
python scripts/init_db.py
```

Edit `.env` and provide a Groq key/model if LLM synthesis is desired. Never commit `.env`; it is ignored by Git. The checked-in `.env.example` contains placeholders only.

### Optional Kaggle execution

For remote prediction/evaluation, install the optional Kaggle dependencies:

```bash
pip install -r requirements-remote.txt
```

Then fill these values in your local `.env` (never commit them):

```dotenv
KAGGLE_USERNAME=your-kaggle-username
KAGGLE_API_TOKEN=your-kaggle-token
```

`KAGGLE_KEY` is supported for older Kaggle tokens; new `KGAT_...` tokens belong in `KAGGLE_API_TOKEN`. Configure the per-model runtime values shown in `.env.example` only when those private Kaggle datasets are available.

## Run locally

Start the API in one terminal:

```bash
source .venv/bin/activate
uvicorn app.api:app --reload
```

Start the Streamlit workspace in a second terminal:

```bash
source .venv/bin/activate
streamlit run ui/streamlit_app.py
```

Open `http://127.0.0.1:8501/`.

## Quick demo

1. Open **Chat** and use **Run sample pipeline**, or ask about the cached evaluation results.
2. Use **PDB Search** with a valid RNA sequence to inspect structural neighbours and template sparsity.
3. Use **Experiments** with `mock-rna-helix` for a fast local prediction artifact.
4. Use **Evaluation** to compare a completed prediction with a reference PDB/ENT file.
5. Use **Benchmarks** to assess targets, register externally retrieved features, run a model comparison, and download the report/CSV.

Example Chat questions:

```text
Which model performed best on Target 1?
Show Target 1 TM-score, RMSD, runtime, and VRAM.
Why is Target 1 considered template-sparse?
Run the sample pipeline for a short RNA sequence.
```

## Real model execution

The scientific adapters (`drfold`, `drfold2`, `protenix`, `trRosettaRNA2`, and `rhofold-plus`) are selected only when their reviewed runtime contract passes preflight. For Kaggle, configure credentials and per-model private runtime datasets in `.env`:

```dotenv
KAGGLE_USERNAME=your-user
KAGGLE_API_TOKEN=your-token
KAGGLE_MODEL_SOURCES={"drfold":["your-user/drfold-runtime"]}
KAGGLE_MODEL_COMMANDS={"drfold":["/usr/bin/env","python","/kaggle/input/drfold-runtime/run.py","{input}","{output}","{features}"]}
KAGGLE_MODEL_RUNTIME_VERSIONS={"drfold":"drfold-kaggle-runtime-v1"}
```

Kaggle prediction and evaluation are separate private stages. Ground truth is not included in prediction packages, and returned artifacts are checksum-validated before local persistence. The simulator is available for offline QA only.

## API overview

- `GET /health`
- `POST /chat`
- `GET /cached-evaluations`
- `POST /pdb/search`, `GET /pdb/{pdb_id}`
- `GET /experiments/models`, `POST /experiments`, `GET /experiments/{id}`
- `POST /evaluations`, `GET /evaluations`, `GET /evaluations/leaderboard`
- `POST /features`, `GET /features`
- `POST /benchmarks/agentic-runs`, `GET /benchmarks/runs/{id}/report`
- `POST /benchmarks/remote-agentic-runs` and its sync/status endpoints

Interactive API documentation is available at `http://127.0.0.1:8000/docs` while the API is running.

## Tests

```bash
source .venv/bin/activate
pytest -q
```

The test suite uses local fixtures and fakes; it does not require live Groq, RCSB, or Kaggle access.

## Repository hygiene

The repository intentionally excludes `.env`, `.venv`, model weights, remote runtime bundles, generated experiment/evaluation artifacts, and local databases. These files can be recreated from the setup instructions or configured private runtime datasets. The small cached RNA3DB demo bundle is retained for the presentation workflow.

## Project scope

This is an Agentic AI course semester project, not a full FYP training system. It orchestrates pretrained predictors and reports their measured behaviour. Scientific comparisons still require appropriate model runtimes, valid references, and domain-expert review.
