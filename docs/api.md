# Phase 5 API

Deletion removes all locally stored forms of that document.

## Search RCSB PDB

`POST /pdb/search`

```json
{
  "sequence": ">optional_header\nGGGAGGACGUAGC...",
  "identity_cutoff": 0.3,
  "limit": 10
}
```

The endpoint accepts plain text or FASTA RNA, normalizes case and whitespace, and permits `A`, `C`, `G`, `U`, and `N`. It returns polymer-entity matches enriched with title, method, resolution, organism, chain, and release metadata, plus a transparent template-availability assessment. Invalid RNA returns `422`; an unavailable RCSB service returns `503`.

## Get PDB entry metadata

`GET /pdb/{pdb_id}` returns title, experimental method, resolution, release date, and the canonical RCSB URL. IDs must contain exactly four letters or digits.

## Chat with a sequence

```json
{
  "message": "Investigate whether this RNA has useful templates",
  "rna_sequence": "GGGAGGACGUAGC...",
  "identity_cutoff": 0.3,
  "pdb_limit": 10
}
```

A sequence routes to the PDB agent. If the message also asks for literature or mentions a prediction method, the supervisor runs the literature agent first and then the PDB agent, returning combined evidence and source links.

## Experiment models

`GET /experiments/models` lists the server-controlled model name, version, execution mode, description, parameter bounds, live availability, setup message, and resource note. The registry includes `mock-rna-helix` for pipeline testing and fixed Kaggle adapters for `drfold`, `drfold2`, `protenix`, `trrosettaRNA2`, and `rhofold-plus`.

## Create and run an experiment

`POST /experiments`

```json
{
  "name": "pipeline smoke test",
  "model_name": "mock-rna-helix",
  "sequence": "ACGUACGUACGU",
  "parameters": {"radius": 8.0, "rise": 2.8, "twist": 32.7},
  "max_retries": 2
}
```

The response includes the normalized sequence, model version, validated parameters, status, attempt count, timestamps, exit code, bounded logs, failure reason, and structure URL. Unknown models or parameters and invalid RNA return `422`.

## Inspect, retry, and download

- `GET /experiments`
- `GET /experiments/{experiment_id}`
- `POST /experiments/{experiment_id}/retry`
- `GET /experiments/{experiment_id}/structure`

Only failed or timed-out experiments with remaining retry allowance can be retried. The structure endpoint returns an ID-scoped PDB file only after successful artifact validation.

## Run through the supervisor

`POST /chat` can explicitly route to the Experiment Agent:

```json
{
  "message": "Run the local pipeline check",
  "rna_sequence": "ACGUACGUACGU",
  "experiment_model": "mock-rna-helix",
  "experiment_parameters": {}
}
```

Supplying `experiment_model` is the explicit execution signal; ordinary research questions never start a local process.

## Create an evaluation

`POST /evaluations` uses multipart form data with `experiment_id`, optional `reference_chain`, and a PDB/ENT `file`. The experiment must be completed and have a valid structure artifact. The response contains aligned P-backbone RMSD, P-lDDT, GDT-TS, matched-residue coverage, sequence identity, chain information, interpretation notes, and artifact URLs. Invalid structures return `422`; a missing experiment returns `404`.

## Evaluation history and leaderboard

- `GET /evaluations`
- `GET /evaluations/{evaluation_id}`
- `GET /evaluations/leaderboard`

The leaderboard groups saved comparisons by model and reports evaluation count, mean and best RMSD, mean P-lDDT, mean GDT-TS, and mean coverage. Comparisons are meaningful only when references and evaluation conditions are comparable.

## Download evaluation artifacts

- `GET /evaluations/{evaluation_id}/reference`
- `GET /evaluations/{evaluation_id}/report`

The reference endpoint returns the checksum-scoped uploaded PDB. The report endpoint returns a Markdown summary containing the metrics and their saved interpretation notes.

## Register external feature provenance

`POST /features` accepts multipart fields `target_id`, `kind`, `source_name`, optional `source_url`, optional `database_version`, `retrieval_date`, optional `metadata_json`, and `file`. Supported kinds are `msa`, `secondary_structure`, and `supporting`. `GET /features?target_id={id}` lists registered artifacts.

The service stores checksums and provenance. It does not generate MSA or secondary structures.

## Run the proposal workflow

`POST /benchmarks/agentic-runs`

```json
{
  "name": "CASP15 template-sparse comparison",
  "target_ids": [4],
  "model_names": ["drfold"],
  "cutoff": "2022-05-27",
  "refresh_template_assessment": false,
  "exclude_template_rich": true
}
```

The supervisor accepts only targets assessed at the requested cutoff and classified as sparse or no-template. It snapshots external-feature provenance, verifies each adapter's input contract, completes all prediction attempts, then reveals ground truth and evaluates results. The response includes exclusions, feature snapshots, candidate numbers, model versions, runtime, peak memory, structural metrics, and a six-agent trace.

- `GET /benchmarks/runs/{run_id}/report`
- `GET /benchmarks/runs/{run_id}/csv`

## Run the hybrid Kaggle workflow

`GET /remote/backends` reports whether the official Kaggle CLI and credentials are ready. `POST /benchmarks/remote-agentic-runs` accepts the normal agentic request plus:

```json
{
  "name": "CASP15 remote comparison",
  "target_ids": [4],
  "model_names": ["drfold"],
  "cutoff": "2022-05-27",
  "execution_backend": "kaggle",
  "accelerator": "gpu"
}
```

Use `POST /benchmarks/remote-agentic-runs/{run_id}/sync` to poll and advance the persisted state machine. `GET /remote/jobs?benchmark_run_id={run_id}` returns prediction/evaluation stages, backend references, attempts, statuses, bounded logs, manifests, errors, and timestamps. `simulator` is accepted as a backend for offline contract QA and is not cloud compute.
