# RNA-Agent architecture

## Phase 5 request paths

The final proposal adds a persisted benchmark orchestration path:

```text
Supervisor Agent
  → validate targets, cutoff, and model availability
  → Template Search Agent: pre-cutoff RCSB evidence and sparse/no-template gate
  → Feature Agent: discover registered external MSA/2D/supporting artifacts and provenance
  → model-specific input contract check
  → Experiment Agent: finish every prediction attempt before opening references
  → Evaluation Agent: US-align RNA TM-score plus RMSD/GDT-TS/local-distance/coverage
  → Reporting Agent: rankings, failures, runtime, peak memory, Markdown, CSV, decision trace
```

Template-rich, unknown, cutoff-mismatched, and feature-incomplete targets are explicitly excluded with reasons. Feature artifacts include source, database version, retrieval date, URL, checksum, filename, and metadata. RNA-Agent does not fabricate MSA or secondary-structure evidence.

The active Chat path is evaluation-grounded. Result questions are classified as evaluation queries and sent to the Evaluation Agent, which combines persisted local metrics, benchmark run records, template-sparsity evidence, and the read-only RNA3DB cache before optional Groq synthesis. Literature retrieval is not required by the semester-project proposal and is not used for these answers.

```text
RNA sequence
  → normalize FASTA/plain text and validate RNA alphabet
  → RCSB sequence search for RNA polymer entities
  → fetch entry and polymer-entity metadata (cached in SQLite)
  → compute a transparent template-availability triage label
  → Groq synthesis constrained to returned structure evidence
  → answer plus direct RCSB entry links

Chat result question
  → supervisor: evaluation_summary
  → Evaluation Agent: local DB + cached RNA3DB bundle
  → Groq synthesis constrained to measured facts
  → answer plus evaluation-context labels
```

RCSB responses are cached for 24 hours by default. Only explicit sequence-search requests send sequence text to RCSB. The availability label is deterministic and reports its evidence and limitations.

```text
Explicit model + RNA sequence
  → supervisor: run_experiment
  → Experiment Agent validates the standardized configuration
  → registry resolves an allowlisted, versioned model adapter
  → subprocess runner (or registry-controlled Docker runner)
  → capture exit code, bounded stdout/stderr, timeout, and failure
  → validate generated PDB artifact
  → persist configuration and lifecycle state in SQLite
  → expose artifact through an ID-scoped download endpoint
```

The initial `mock-rna-helix` adapter provides deterministic end-to-end verification. It is explicitly marked as non-scientific. Model names, images, commands, and supported parameters are controlled by server-side adapters rather than user-supplied commands.

The official `drfold` adapter runs the published pipeline through a project-owned path-safe driver: PETfold/RNAfold features, three geometry-potential networks, six end-to-end predictions, potential-guided folding, Arena full-atom reconstruction, and OpenMM refinement. A preflight gate checks source files, executables, model weights, and Python imports before a run can be created.

## Hybrid local + Kaggle execution

The agentic benchmark can use `local`, `kaggle`, or the QA-only `simulator` backend. Kaggle is a recoverable, two-stage workflow rather than a long-lived HTTP request:

```text
Local supervisor / template gate / feature provenance
  → private prediction kernel bundle (sequence + discovered features; no reference)
  → persistent job ledger + status/output checksum sync
  → only after every prediction is terminal: private evaluation kernel bundle
     (prediction + ground truth + US-align)
  → checksum-validated metrics and structures returned locally
  → SQLite persistence + local Markdown/CSV/LLM reporting
```

Every remote job stores its backend reference, stage, attempts, package/output paths, bounded logs, manifests, timestamps, error, and parent prediction job. App restarts do not lose the orchestration state. Failed remote attempts are retried once. The UI's **Sync / advance remote run** action polls the external backend, validates artifact checksums, and advances the state machine. The local simulator executes the exact same portable bundles and exists for offline QA; it is clearly marked as non-cloud compute.

Kaggle kernels are private by default, internet access is off by default, commands never invoke a shell, and credentials are passed only to the Kaggle CLI process—not uploaded in job bundles. Real model runtimes are configured server-side through `KAGGLE_MODEL_SOURCES`, `KAGGLE_MODEL_COMMANDS`, and an optional runtime version. Each model has its own fixed private runtime dataset and reviewed entrypoint; `{input}`, `{output}`, and `{features}` are expanded as individual argv values. The LLM never generates model code for an individual sequence.

Each job's non-code inputs are first published as a private, job-scoped Kaggle dataset. RNA-Agent waits until that dataset reports `ready`, attaches it to the private kernel, and persists the actual Kaggle-generated kernel slug. New `KGAT_...` access tokens are supplied as `KAGGLE_API_TOKEN`; transient polling/API errors remain recoverable and do not falsely terminate a running job.

```text
Completed experiment + reference PDB
  → validate bounded UTF-8 PDB/ENT upload
  → parse the first model and select the requested or longest RNA chain
  → match one phosphorus atom per residue in sequence order
  → align prediction to reference with the Kabsch algorithm
  → calculate RMSD, P-lDDT, GDT-TS, coverage, and sequence identity
  → persist metrics and checksum-scoped reference artifact in SQLite/local storage
  → expose history, leaderboard, Markdown report, and interactive previews
```

The metric interface is intentionally extensible. The initial implementation is a transparent backbone-level evaluator; future full-atom metrics or external scientific tools can be added without changing the experiment lifecycle or stored API contract.

## Safety boundaries

- The LLM cannot construct filesystem paths or execute commands.
- RNA sequences are validated before an external request and are not persisted in the API cache.
- PDB IDs are strictly validated before building metadata request paths.
- Template availability is presented as triage, not proof of template suitability.
- Experiment commands never invoke a shell and child processes receive no API secrets.
- Docker execution disables networking, drops capabilities, uses a read-only root filesystem, and applies CPU, memory, and process limits.
- Experiment directories and downloadable artifacts are derived from database IDs and checked against the configured experiment root.
- Logs and artifacts have configured size bounds; timed-out process groups are terminated.
- Ground-truth files are not opened until all selected prediction attempts have terminated.
- Remote prediction packages contain no reference path, bytes, filename, or metrics; evaluation packages are created only after the prediction barrier.
- Remote results are accepted only when stage, request checksum, required filenames, and artifact checksums match the persisted contract.
- Agentic runs preserve exclusions, feature provenance, model versions, failures, runtime, peak memory, and the full decision trace.
- Reference uploads are extension-, size-, text-, and RNA-content-validated before persistence.
- Evaluation artifact paths are checksum-derived and checked against the configured evaluation root.
- Metric limitations and automatic chain selection are included in every saved result and report.
