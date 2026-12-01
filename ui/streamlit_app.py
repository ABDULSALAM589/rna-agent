"""Modern Streamlit workspace for the RNA-Agent research system."""

import json
from html import escape
import os
from pathlib import Path
import re

import httpx
import pandas as pd
import streamlit as st

try:
    from ui.structure_viewer import render_structure_viewer
except ModuleNotFoundError:  # Streamlit adds the script directory, not always the project root.
    from structure_viewer import render_structure_viewer

API_URL = os.getenv("RNA_AGENT_API_URL", "http://127.0.0.1:8000")
REQUEST_TIMEOUT = 180
PROJECT_ROOT = Path(__file__).resolve().parent.parent

st.set_page_config(
    page_title="RNA-Agent · Research Workspace",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    f"<style>{Path(__file__).with_name('styles.css').read_text()}</style>",
    unsafe_allow_html=True,
)


def api_get(path: str, timeout: int = 20) -> httpx.Response:
    response = httpx.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response


def get_health() -> dict:
    try:
        return api_get("/health", timeout=5).json()
    except httpx.HTTPError:
        return {"status": "offline", "phase": "—", "llm_configured": False}


def get_cached_evaluations() -> dict:
    """Load the read-only demo bundle without triggering any inference."""
    try:
        return api_get("/cached-evaluations", timeout=5).json()
    except (httpx.HTTPError, ValueError):
        cache_path = PROJECT_ROOT / "data" / "cache" / "rna3db_demo.json"
        if not cache_path.is_file():
            return {}
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return {}


def read_cached_structure(relative_path: str) -> str | None:
    path = PROJECT_ROOT / relative_path
    try:
        return path.read_text(encoding="utf-8") if path.is_file() else None
    except OSError:
        return None


def filter_pdb_chain(pdb_text: str, chain_id: str) -> str:
    """Keep one RNA chain for a readable native-vs-predicted preview."""
    selected = []
    for line in pdb_text.splitlines():
        record = line[:6].strip()
        if record == "ATOM":
            if len(line) >= 22 and line[21].strip() == chain_id:
                selected.append(line)
        elif record in {"MODEL", "ENDMDL", "TER"}:
            selected.append(line)
    return "\n".join(selected) + ("\n" if selected else "")


def error_detail(response: httpx.Response) -> str:
    try:
        return response.json().get("detail", response.text)
    except ValueError:
        return response.text


def page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <section class="rna-hero">
          <div class="rna-eyebrow">{escape(eyebrow)}</div>
          <h1>{escape(title)}</h1>
          <p>{escape(description)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def metric_strip(items: list[tuple[str, str]]) -> None:
    cards = "".join(
        f'<div class="rna-metric"><div class="rna-metric-value">{escape(str(value))}</div>'
        f'<div class="rna-metric-label">{escape(label)}</div></div>'
        for value, label in items
    )
    st.markdown(f'<div class="rna-metric-grid">{cards}</div>', unsafe_allow_html=True)


def section_intro(title: str, description: str) -> None:
    st.markdown(
        f'<div class="rna-section-title">{escape(title)}</div>'
        f'<div class="rna-section-copy">{escape(description)}</div>',
        unsafe_allow_html=True,
    )


def status_badge(value: str) -> str:
    normalized = value.lower().replace(" ", "_")
    allowed = {
        "high", "medium", "low", "unknown", "queued", "running",
        "completed", "failed", "timed_out",
    }
    css_class = normalized if normalized in allowed else "unknown"
    return f'<span class="rna-badge {css_class}">{escape(value.replace("_", " "))}</span>'


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"Evidence sources · {len(sources)}"):
        for source in sources:
            if source["provider"] == "local_pdf":
                score = source.get("similarity_score")
                score_text = f" · similarity {score:.2f}" if score is not None else ""
                st.markdown(
                    f"- **{source['title']}**, page {source['page']}, "
                    f"chunk {source['chunk_index']}{score_text}"
                )
            elif source["provider"] == "rcsb_pdb":
                st.markdown(f"- [{source['title']}]({source['url']}) · RCSB PDB")
            elif source["provider"] == "local_experiment":
                st.markdown(f"- [{source['title']}]({API_URL}{source['url']}) · Local experiment")
            elif source["provider"] == "evaluation_context":
                st.markdown(f"- **{source['title']}** · measured evaluation context")
            elif source["provider"] == "benchmark_report":
                st.markdown(f"- [{source['title']}]({API_URL}{source['url']}) · benchmark report")
            else:
                label = f"{source['title']} ({source.get('year') or 'n.d.'})"
                target = source.get("url") or (
                    f"https://doi.org/{source['doi']}" if source.get("doi") else None
                )
                st.markdown(f"- [{label}]({target})" if target else f"- {label}")


def _sequence_from_text(text: str) -> str | None:
    """Extract a contiguous RNA sequence from a natural-language chat prompt."""
    lines = [
        line.strip() for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith(">")
    ]
    fasta_body = "".join(lines).upper().replace(" ", "")
    if fasta_body and re.fullmatch(r"[ACGU]+", fasta_body) and len(fasta_body) >= 3:
        return fasta_body
    candidates = re.findall(r"(?<![A-Z])[ACGU]{8,200}(?![A-Z])", text.upper())
    return max(candidates, key=len) if candidates else None


def _is_pipeline_prompt(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:run|start|execute|launch)\b.{0,40}\b(?:full|complete|agentic|entire|poori|puri)?\s*(?:benchmark|workflow|pipeline)\b",
            text,
            re.I,
        )
        or re.search(r"\b(?:full|complete|agentic|entire|poori|puri)\s+(?:benchmark|workflow|pipeline)\b", text, re.I)
    )


def _pipeline_model_from_prompt(text: str) -> str:
    lowered = text.casefold()
    compact = lowered.replace(" ", "")
    aliases = (
        ("drfold2", "drfold2"),
        ("drfold", "drfold"),
        ("rhofold+", "rhofold-plus"),
        ("rhofold-plus", "rhofold-plus"),
        ("trrosettarna2", "trrosettaRNA2"),
        ("protenix", "protenix"),
    )
    for alias, model in aliases:
        if alias in compact:
            return model
    # The mock adapter is deterministic and fast, making the chat demo safe to
    # run live. Users can request a real model by naming it in the prompt.
    return "mock-rna-helix"


def render_chat() -> None:
    page_header(
        "Evaluation copilot",
        "Run the pipeline. Ask from the results.",
        "Use Chat as the front door for template checks, benchmark status, and grounded model comparisons.",
    )
    metric_strip([
        ("Pipeline", "Agentic workflow"),
        ("Metrics", "Grounded evaluations"),
    ])

    if "messages" not in st.session_state:
        st.session_state.messages = []

    suggested_prompt = None
    if not st.session_state.messages:
        section_intro("Ask about the pipeline", "Type a question or start the complete workflow from this same chat box.")
        suggestion_cols = st.columns(4, gap="small")
        suggestions = [
            ("Run sample pipeline", "Run the complete agentic pipeline for sample CASP15 R1117v2 using the fast demo model."),
            ("Best model", "Which model performed best across the saved evaluations?"),
            ("Target metrics", "Show Target 1 TM-score, RMSD, runtime and VRAM."),
            ("Template audit", "Why was the target classified as template-sparse?"),
        ]
        for column, (label, prompt_text) in zip(suggestion_cols, suggestions):
            if column.button(label, use_container_width=True):
                suggested_prompt = prompt_text

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])
            for warning in message.get("warnings", []):
                st.warning(warning)

    typed_prompt = st.chat_input("Ask about predictions, metrics, templates, or run the full pipeline…")
    prompt = typed_prompt or suggested_prompt
    if prompt:
        pipeline_requested = _is_pipeline_prompt(prompt)
        pipeline_target_ids: list[int] = []
        pipeline_model_names: list[str] = []
        pipeline_cutoff = "2022-05-27"
        pipeline_refresh_template_assessment = False
        pipeline_sequence = _sequence_from_text(prompt)

        # A pipeline request can name a registered target (for example, the
        # short R1117v2 demo). The chat remains the only UI entry point; this
        # lookup simply supplies the reference target required for evaluation.
        if pipeline_requested:
            try:
                chat_targets = api_get("/benchmarks/targets").json()
            except httpx.HTTPError:
                chat_targets = []
            normalized_prompt = re.sub(r"[^a-z0-9]+", "", prompt.casefold())
            selected_target = None
            if pipeline_sequence:
                for target in chat_targets:
                    if target.get("sequence", "").upper() == pipeline_sequence.upper():
                        selected_target = target
                        break
            if selected_target is None and ("r1117v2" in normalized_prompt or "sample" in normalized_prompt):
                short_targets = [
                    target for target in chat_targets
                    if target.get("sequence_length", 9999) <= 40
                    and "QA synthetic" not in target.get("name", "")
                ]
                selected_target = min(short_targets, key=lambda item: item.get("sequence_length", 9999), default=None)
            if selected_target:
                pipeline_target_ids = [selected_target["id"]]
                pipeline_sequence = selected_target.get("sequence") or pipeline_sequence
            pipeline_model_names = [_pipeline_model_from_prompt(prompt)]
            pipeline_refresh_template_assessment = True

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Coordinating the pipeline and checking measured results…"):
                    response = httpx.post(
                        f"{API_URL}/chat",
                        json={
                            "message": prompt,
                            "rna_sequence": pipeline_sequence or None,
                            "pipeline_run": pipeline_requested,
                            "benchmark_target_ids": pipeline_target_ids,
                            "benchmark_model_names": pipeline_model_names,
                            "benchmark_cutoff": pipeline_cutoff,
                            "benchmark_refresh_template_assessment": pipeline_refresh_template_assessment,
                        },
                        timeout=REQUEST_TIMEOUT,
                    )
                response.raise_for_status()
                payload = response.json()
                st.markdown(payload["answer"])
                render_sources(payload["sources"])
                for warning in payload["warnings"]:
                    st.warning(warning)
                if payload.get("debug"):
                    with st.expander("Agent trace"):
                        st.json(payload["debug"])
                assistant_message = {
                    "role": "assistant",
                    "content": payload["answer"],
                    "sources": payload["sources"],
                    "warnings": payload["warnings"],
                }
            except (httpx.HTTPError, KeyError) as exc:
                answer = f"The local RNA-Agent API could not complete the request: {exc}"
                st.error(answer)
                assistant_message = {"role": "assistant", "content": answer}
        st.session_state.messages.append(assistant_message)
        st.rerun()


def render_pdb_search() -> None:
    page_header(
        "Structure discovery",
        "Find structural neighbours.",
        "Search RNA polymer entities in RCSB PDB and assess whether useful templates may be available.",
    )
    with st.container(border=True):
        section_intro("Sequence search", "FASTA and plain RNA are supported · A, C, G, U, and N")
        sequence = st.text_area(
            "RNA sequence", height=175,
            placeholder=">optional_fasta_header\nGGGAGGACGU…",
            label_visibility="collapsed",
        )
        cutoff_col, limit_col, action_col = st.columns([2, 1, 1.2], vertical_alignment="bottom")
        with cutoff_col:
            cutoff = st.slider("Minimum sequence identity", 0.1, 1.0, 0.3, 0.05, format="%.2f")
        with limit_col:
            limit = st.selectbox("Maximum matches", [5, 10, 20, 50], index=1)
        with action_col:
            search_clicked = st.button(
                "Search structures", type="primary", use_container_width=True,
                disabled=not sequence.strip(),
            )

    if search_clicked:
        with st.spinner("Searching RNA polymer entities and enriching structure metadata…"):
            try:
                response = httpx.post(
                    f"{API_URL}/pdb/search",
                    json={"sequence": sequence, "identity_cutoff": cutoff, "limit": limit},
                    timeout=REQUEST_TIMEOUT,
                )
                if not response.is_success:
                    st.error(error_detail(response))
                    return
                st.session_state.pdb_result = response.json()
            except httpx.HTTPError as exc:
                st.error(f"PDB search failed: {exc}")
                return

    payload = st.session_state.get("pdb_result")
    if not payload:
        section_intro("How to read the result", "The assessment is a triage signal, not proof of template suitability.")
        st.markdown(
            '<div class="rna-empty">Paste an RNA sequence to discover similar structures, experimental methods, organisms, chains, and resolution.</div>',
            unsafe_allow_html=True,
        )
        return
    availability = payload["template_availability"]
    matches = payload["matches"]
    section_intro("Template landscape", "Assessment based on returned match count and sequence identity.")
    with st.container(border=True):
        badge_col, count_col, identity_col = st.columns([2, 1, 1])
        badge_col.markdown(status_badge(availability), unsafe_allow_html=True)
        count_col.metric("Matches", len(matches))
        best_identity = max((item.get("identity") or 0 for item in matches), default=0)
        identity_col.metric("Best identity", f"{best_identity:.1%}" if matches else "—")
        st.caption(payload["reasoning_summary"])
        for warning in payload["warnings"]:
            st.warning(warning)
    if not matches:
        st.info("No structures met the selected identity cutoff.")
        return
    rows = [
        {
            "PDB": item["pdb_id"], "Entity": item["entity_id"],
            "Identity": (
                item["identity"] * 100 if item.get("identity") is not None else None
            ),
            "Method": item.get("method"),
            "Resolution (Å)": item.get("resolution"), "Organism": item.get("organism"),
            "Chains": ", ".join(item.get("chains") or []), "RCSB": item["url"],
        }
        for item in matches
    ]
    st.dataframe(
        rows, use_container_width=True, hide_index=True,
        column_config={
            "Identity": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "RCSB": st.column_config.LinkColumn(display_text="Open ↗"),
        },
    )


def render_experiments() -> None:
    page_header(
        "Local model workspace",
        "Run reproducible experiments.",
        "Configure, execute, and track RNA prediction jobs with persistent artifacts and failure-aware logs.",
    )
    try:
        models = api_get("/experiments/models").json()
        experiments = api_get("/experiments").json()
    except httpx.HTTPError as exc:
        st.error(f"Could not load the experiment workspace: {exc}")
        return
    completed = sum(item["status"] == "completed" for item in experiments)
    failed = sum(item["status"] in {"failed", "timed_out"} for item in experiments)
    metric_strip([
        (str(len(experiments)), "Total experiments"),
        (str(completed), "Completed runs"),
        (str(failed), "Needs attention"),
    ])

    labels = {
        (
            f"{item['name']} · v{item['version']} · {item['execution_mode']}"
            + (" · setup required" if not item.get("available", True) else "")
        ): item
        for item in models
    }
    with st.container(border=True):
        section_intro("New experiment", "Select an installed model and provide a validated RNA sequence.")
        setup_col, sequence_col = st.columns([1, 1.35], gap="large")
        with setup_col:
            selected_label = st.selectbox("Prediction model", list(labels))
            selected_model = labels[selected_label]
            name = st.text_input("Experiment name", value="RNA prediction")
            st.caption(selected_model["description"])
            if selected_model.get("resource_note"):
                st.caption(selected_model["resource_note"])
            if not selected_model.get("available", True):
                st.warning(selected_model.get("availability_message", "Model setup is incomplete."))
        with sequence_col:
            sequence = st.text_area(
                "RNA sequence", height=125,
                placeholder=">optional_fasta_header\nGGGAGGACGU…",
                key="experiment-sequence",
            )
        with st.expander("Advanced model parameters"):
            parameter_columns = st.columns(max(1, len(selected_model["parameters"])))
            parameters = {}
            for column, (parameter, rules) in zip(parameter_columns, selected_model["parameters"].items()):
                with column:
                    parameters[parameter] = st.number_input(
                        parameter.replace("_", " ").title(),
                        min_value=float(rules["minimum"]),
                        max_value=float(rules["maximum"]),
                        value=float(rules["default"]),
                        key=f"experiment-param-{selected_model['name']}-{parameter}",
                    )
        st.caption("The mock model checks the pipeline only; it is not a scientific predictor.")
        run_clicked = st.button(
            "Run experiment", type="primary", use_container_width=True,
            disabled=(not sequence.strip() or not selected_model.get("available", True)),
        )
        if run_clicked:
            with st.spinner("Executing the local prediction job…"):
                try:
                    response = httpx.post(
                        f"{API_URL}/experiments",
                        json={
                            "name": name, "model_name": selected_model["name"],
                            "sequence": sequence, "parameters": parameters,
                        },
                        timeout=REQUEST_TIMEOUT,
                    )
                    if response.is_success:
                        result = response.json()
                        if result["status"] == "completed":
                            st.success(f"Experiment #{result['id']} completed successfully.")
                        else:
                            st.error(result.get("error_message") or "Experiment failed.")
                        st.rerun()
                    else:
                        st.error(error_detail(response))
                except httpx.HTTPError as exc:
                    st.error(f"Experiment request failed: {exc}")

    section_intro("Run history", "Outputs and logs remain available between sessions.")
    if not experiments:
        st.markdown(
            '<div class="rna-empty">No experiments yet. Your first completed run will appear here.</div>',
            unsafe_allow_html=True,
        )
    for item in experiments:
        with st.container(border=True):
            title_col, badge_col = st.columns([5, 1], vertical_alignment="center")
            title_col.markdown(f"**#{item['id']} · {item['name']}**")
            title_col.caption(
                f"{item['model_name']} v{item['model_version']} · {item['sequence_length']} nt · "
                f"{item['attempt_count']} attempt{'s' if item['attempt_count'] != 1 else ''}"
            )
            badge_col.markdown(status_badge(item["status"]), unsafe_allow_html=True)
            if item.get("error_message"):
                st.error(item["error_message"])
            download_col, retry_col, detail_col = st.columns([1.4, 1, 4])
            if item.get("structure_url"):
                download_col.link_button(
                    "Download PDB", f"{API_URL}{item['structure_url']}",
                    use_container_width=True,
                )
            retry_allowed = (
                item["status"] in {"failed", "timed_out"}
                and item["attempt_count"] <= item["max_retries"]
            )
            if retry_col.button(
                "Retry", key=f"retry-experiment-{item['id']}",
                disabled=not retry_allowed, use_container_width=True,
            ):
                retry_response = httpx.post(
                    f"{API_URL}/experiments/{item['id']}/retry", timeout=REQUEST_TIMEOUT
                )
                if retry_response.is_success:
                    st.rerun()
                else:
                    st.error(error_detail(retry_response))
            execution_facts = [
                f"Started {item.get('started_at') or '—'}",
                f"Exit code {item.get('exit_code') if item.get('exit_code') is not None else '—'}",
            ]
            if item.get("runtime_seconds") is not None:
                execution_facts.append(f"Runtime {item['runtime_seconds']:.2f}s")
            if item.get("peak_memory_mb") is not None:
                execution_facts.append(f"Peak memory {item['peak_memory_mb']:.1f} MB")
            detail_col.caption(" · ".join(execution_facts))
            with st.expander("Configuration and execution logs"):
                st.json({
                    "parameters": item["parameters"],
                    "execution_mode": item["execution_mode"],
                    "started_at": item.get("started_at"),
                    "completed_at": item.get("completed_at"),
                })
                if item.get("stdout"):
                    st.code(item["stdout"], language="text")
                if item.get("stderr"):
                    st.code(item["stderr"], language="text")

    # The Drive-derived RNA3DB bundle is deliberately read-only.  Showing it
    # beside the live history makes the short demo targets immediately visible
    # without submitting another Kaggle job or implying that cached metrics are
    # a new local inference run.
    cached_bundle = get_cached_evaluations()
    if cached_bundle.get("targets") and cached_bundle.get("records"):
        st.divider()
        render_cached_evaluation_demo(cached_bundle)


def render_benchmarks() -> None:
    page_header(
        "Reproducible datasets",
        "Build and run RNA benchmarks.",
        "Organize reference structures, label template sparsity, and evaluate available predictors on identical targets.",
    )
    try:
        targets = api_get("/benchmarks/targets").json()
        runs = api_get("/benchmarks/runs").json()
        models = api_get("/experiments/models").json()
        features = api_get("/features").json()
        remote_backends = api_get("/remote/backends").json()
    except httpx.HTTPError as exc:
        st.error(f"Could not load benchmarks: {exc}")
        return
    metric_strip([
        (str(len(targets)), "Reference targets"),
        (str(sum(item["template_class"] == "no-template" for item in targets)), "No pre-cutoff template"),
        (str(sum(item["template_class"] == "sparse" for item in targets)), "Template-sparse"),
        (str(len(runs)), "Batch runs"),
    ])

    upload_tab, rcsb_tab = st.tabs(["Upload reference", "Import from RCSB"])
    with upload_tab:
        with st.form("benchmark-upload"):
            left, middle, right = st.columns([2, 1, 1])
            name = left.text_input("Target name", placeholder="RNA target 01")
            chain = middle.text_input("RNA chain · optional", max_chars=4)
            template_class = right.selectbox("Template class", ["unknown", "no-template", "sparse", "rich"])
            pdb_id = st.text_input("PDB ID · optional", max_chars=4)
            notes = st.text_area("Notes · optional", height=70)
            reference = st.file_uploader("Reference PDB/ENT", type=["pdb", "ent"], key="benchmark-upload-file")
            submitted = st.form_submit_button("Add benchmark target", type="primary", use_container_width=True)
        if submitted:
            if not name.strip() or reference is None:
                st.error("Target name and reference PDB are required.")
            else:
                response = httpx.post(
                    f"{API_URL}/benchmarks/targets",
                    data={"name": name, "chain": chain, "template_class": template_class, "pdb_id": pdb_id, "notes": notes},
                    files={"file": (reference.name, reference.getvalue(), "chemical/x-pdb")},
                    timeout=REQUEST_TIMEOUT,
                )
                if response.is_success:
                    st.success("Benchmark target saved.")
                    st.rerun()
                else:
                    st.error(error_detail(response))
    with rcsb_tab:
        with st.form("benchmark-rcsb"):
            pdb_col, chain_col, class_col = st.columns([1, 1, 1])
            remote_pdb = pdb_col.text_input("PDB ID", max_chars=4, key="benchmark-rcsb-id")
            remote_chain = chain_col.text_input("RNA chain · optional", max_chars=4, key="benchmark-rcsb-chain")
            remote_class = class_col.selectbox("Template class", ["unknown", "no-template", "sparse", "rich"], key="benchmark-rcsb-class")
            remote_name = st.text_input("Display name · optional")
            remote_notes = st.text_area("Notes · optional", height=70, key="benchmark-rcsb-notes")
            imported = st.form_submit_button("Download and add from RCSB", type="primary", use_container_width=True)
        if imported:
            try:
                response = httpx.post(
                    f"{API_URL}/benchmarks/import-rcsb",
                    json={"pdb_id": remote_pdb, "chain": remote_chain or None, "name": remote_name or None, "template_class": remote_class, "notes": remote_notes or None},
                    timeout=REQUEST_TIMEOUT,
                )
                if response.is_success:
                    st.success("RCSB target imported with archive metadata.")
                    st.rerun()
                else:
                    st.error(error_detail(response))
            except httpx.HTTPError as exc:
                st.error(f"RCSB import failed: {exc}")

    section_intro("Benchmark dataset", "Every target preserves its evaluated chain and reference artifact.")
    if targets:
        with st.container(border=True):
            st.markdown("**Automatic template-sparsity assessment**")
            cutoff_col, targets_col = st.columns([1, 3])
            cutoff = cutoff_col.text_input("Archive cutoff", value="2022-05-27", key="template-cutoff")
            classify_options = {
                f"#{item['id']} · {item['name']}": item["id"] for item in targets
            }
            selected_for_classification = targets_col.multiselect(
                "Targets to assess", list(classify_options), default=list(classify_options)
            )
            st.caption(
                "RCSB hits released after the cutoff and the target's own PDB entry are excluded. "
                "Rich requires ≥80% identity and ≥80% query coverage; other eligible hits are sparse."
            )
            if st.button(
                "Assess template sparsity", type="primary", use_container_width=True,
                disabled=not selected_for_classification,
            ):
                with st.spinner("Searching RCSB and applying the temporal cutoff…"):
                    response = httpx.post(
                        f"{API_URL}/benchmarks/templates/classify",
                        json={
                            "target_ids": [classify_options[label] for label in selected_for_classification],
                            "cutoff": cutoff, "identity_cutoff": 0.3, "search_limit": 50,
                        },
                        timeout=300,
                    )
                if response.is_success:
                    st.success(f"Assessed {len(response.json())} targets with archived evidence.")
                    st.rerun()
                else:
                    st.error(error_detail(response))
        st.dataframe(
            pd.DataFrame(targets)[["id", "name", "sequence_length", "template_class", "best_template_pdb_id", "best_template_identity", "best_template_coverage", "template_cutoff"]],
            hide_index=True, use_container_width=True,
        )
        assessed = [item for item in targets if item.get("template_assessed_at")]
        if assessed:
            assessment_options = {f"#{item['id']} · {item['name']}": item for item in assessed}
            selected_assessment = st.selectbox("Template evidence", list(assessment_options))
            assessment = assessment_options[selected_assessment]
            st.caption(
                f"Class: {assessment['template_class']} · cutoff: {assessment['template_cutoff']} · "
                f"best pre-cutoff template: {assessment.get('best_template_pdb_id') or 'none'}"
            )
            if assessment.get("template_evidence"):
                st.dataframe(pd.DataFrame(assessment["template_evidence"]), hide_index=True, use_container_width=True)
        target_options = {
            f"#{item['id']} · {item['name']} · {item['sequence_length']} nt": item["id"]
            for item in targets
        }
        feature_tab, run_tab = st.tabs(["External feature provenance", "Agentic benchmark"])
        with feature_tab:
            st.caption(
                "Register MSA, secondary-structure, or supporting files retrieved from a trusted external source. "
                "RNA-Agent records provenance and does not generate these artifacts."
            )
            with st.form("feature-register"):
                feature_target = st.selectbox("Target", list(target_options))
                kind_col, source_col, version_col = st.columns([1, 2, 1])
                feature_kind = kind_col.selectbox("Artifact type", ["msa", "secondary_structure", "supporting"])
                source_name = source_col.text_input("Source/database", placeholder="Rfam, RNAcentral, published supplement…")
                database_version = version_col.text_input("Version · optional")
                url_col, date_col = st.columns([3, 1])
                source_url = url_col.text_input("Source URL · optional")
                retrieval_date = date_col.text_input("Retrieval date", value=str(pd.Timestamp.today().date()))
                feature_file = st.file_uploader(
                    "Retrieved artifact",
                    type=["a3m", "aln", "fa", "fasta", "sto", "bpseq", "ct", "dbn", "dot", "json", "csv", "npz", "txt", "tsv"],
                    key="feature-artifact",
                )
                feature_submitted = st.form_submit_button("Register external artifact", type="primary", use_container_width=True)
            if feature_submitted:
                if not source_name.strip() or feature_file is None:
                    st.error("Source/database and artifact file are required.")
                else:
                    response = httpx.post(
                        f"{API_URL}/features",
                        data={
                            "target_id": target_options[feature_target], "kind": feature_kind,
                            "source_name": source_name, "source_url": source_url,
                            "database_version": database_version, "retrieval_date": retrieval_date,
                            "metadata_json": "{}",
                        },
                        files={"file": (feature_file.name, feature_file.getvalue(), "application/octet-stream")},
                        timeout=REQUEST_TIMEOUT,
                    )
                    if response.is_success:
                        st.success("External artifact and provenance registered.")
                        st.rerun()
                    else:
                        st.error(error_detail(response))
            if features:
                st.dataframe(
                    pd.DataFrame(features)[["target_name", "kind", "source_name", "database_version", "retrieval_date", "filename"]],
                    hide_index=True, use_container_width=True,
                )
            else:
                st.info("No external feature artifacts are registered. Sequence-only models can still run.")

        with run_tab:
            available_models = [item["name"] for item in models if item["available"]]
            st.markdown("**One-click proposal workflow**")
            st.caption(
                "Supervisor → Template Search → Feature Discovery → Experiment → Evaluation → Reporting. "
                "Template-rich targets are excluded and ground truth remains unopened until all predictions finish."
            )
            run_name = st.text_input("Run name", value="Template-sparse RNA benchmark")
            fast_demo = st.checkbox(
                "Fast demo mode (short real target + reuse cached results)",
                value=False,
                help=(
                    "Limits the run to valid targets up to 40 nt. The first uncached DRfold "
                    "run still uses the fixed Kaggle runtime; later identical demos reuse "
                    "the checksum-validated result."
                ),
            )
            if fast_demo:
                st.info(
                    "Demo profile: short sequences only, fixed per-model Kaggle code/runtime, "
                    "and no LLM-generated model code."
                )
            scientific_targets = [
                (label, item) for label, target_id in target_options.items()
                for item in targets if item["id"] == target_id and "QA synthetic" not in item["name"]
            ]
            run_target_options = (
                {
                    label: target_id for label, target_id in target_options.items()
                    for item in targets
                    if item["id"] == target_id and item["sequence_length"] <= 40
                }
                if fast_demo else target_options
            )
            if fast_demo and not run_target_options:
                st.warning("No valid target shorter than 40 nt is currently imported.")
            eligible_scientific_targets = [
                (label, item) for label, item in scientific_targets
                if not fast_demo or item["sequence_length"] <= 40
            ]
            default_targets = (
                [min(eligible_scientific_targets, key=lambda pair: pair[1]["sequence_length"])[0]]
                if eligible_scientific_targets else list(run_target_options)[:1]
            )
            default_models = ["drfold"] if "drfold" in available_models else available_models[:1]
            selected_targets = st.multiselect("Targets", list(run_target_options), default=default_targets)
            backend_labels = {"Local machine": "local"}
            for backend in remote_backends:
                label = (
                    f"Kaggle · {'ready' if backend['available'] else 'setup required'}"
                    if backend["name"] == "kaggle"
                    else "Remote lifecycle simulator · QA only"
                )
                backend_labels[label] = backend["name"]
            backend_label = st.selectbox(
                "Execution backend", list(backend_labels),
                help="Kaggle uses private, persistent remote jobs. The simulator validates the same two-stage contract without external compute.",
            )
            execution_backend = backend_labels[backend_label]
            accelerator = "none"
            if execution_backend == "kaggle":
                accelerator = st.selectbox("Kaggle accelerator", ["gpu", "none", "tpu"])
                kaggle = next(item for item in remote_backends if item["name"] == "kaggle")
                if not kaggle["available"]:
                    st.warning(kaggle["message"])
            elif execution_backend == "simulator":
                st.info("QA mode executes portable bundles locally; it does not provide cloud GPU compute.")
            model_options = (
                available_models if execution_backend == "local"
                else [item["name"] for item in models]
            )
            remote_defaults = (
                ["drfold"] if execution_backend == "kaggle" and "drfold" in model_options
                else (["mock-rna-helix"] if "mock-rna-helix" in model_options else model_options[:1])
            )
            selected_models = st.multiselect(
                "Models", model_options,
                default=default_models if execution_backend == "local" else remote_defaults,
                help="Remote models do not need a local installation, but each real predictor needs a configured private Kaggle runtime dataset and command.",
            )
            run_cutoff = st.text_input("Historical cutoff", value=cutoff, key="agentic-run-cutoff")
            refresh_assessment = st.checkbox(
                "Refresh RCSB template assessment before running",
                value=False,
                help="Enable when the selected targets have not already been assessed with this exact cutoff.",
            )
            for model in models:
                if model["name"] in selected_models:
                    st.caption(
                        f"{model['name']} {model['version']} · required external features: "
                        f"{', '.join(model.get('required_features') or []) or 'none'} · "
                        f"{model.get('input_note') or ''}"
                    )
            submit_disabled = not selected_targets or not selected_models or (
                execution_backend == "kaggle" and not next(
                    item for item in remote_backends if item["name"] == "kaggle"
                )["available"]
            )
            if st.button("Run agentic benchmark", type="primary", use_container_width=True, disabled=submit_disabled):
                with st.spinner("Supervisor is packaging the leakage-safe workflow…"):
                    endpoint = (
                        "/benchmarks/agentic-runs" if execution_backend == "local"
                        else "/benchmarks/remote-agentic-runs"
                    )
                    body = {
                        "name": run_name,
                        "target_ids": [run_target_options[label] for label in selected_targets],
                        "model_names": selected_models,
                        "cutoff": run_cutoff,
                        "refresh_template_assessment": refresh_assessment,
                        "exclude_template_rich": True,
                        "demo_mode": fast_demo,
                        "reuse_completed_results": fast_demo,
                    }
                    if execution_backend != "local":
                        body.update(execution_backend=execution_backend, accelerator=accelerator)
                    response = httpx.post(
                        f"{API_URL}{endpoint}", json=body,
                        timeout=3600,
                    )
                if response.is_success:
                    payload = response.json()
                    if execution_backend == "local":
                        st.success(
                            f"Agentic run #{payload['id']} completed: {payload['completed_jobs']} successful, "
                            f"{payload['failed_jobs']} failed, {len(payload['excluded_targets'])} excluded."
                        )
                    else:
                        st.success(
                            f"Remote run #{payload['id']} submitted. Use Sync / advance below to retrieve progress and artifacts."
                        )
                    st.rerun()
                else:
                    st.error(error_detail(response))
    else:
        st.info("Add a reference target to enable batch experiments.")

    section_intro("Batch history", "Download analysis-ready CSV or a human-readable report.")
    for run in runs:
        with st.container(border=True):
            cols = st.columns([3, 1, 1, 1])
            cols[0].markdown(f"**#{run['id']} · {run['name']}**")
            cols[1].metric("Completed", run["completed_jobs"])
            cols[2].metric("Failed", run["failed_jobs"])
            cols[3].markdown(status_badge(run["status"]), unsafe_allow_html=True)
            if run.get("execution_backend", "local") != "local" and run["status"] not in {"completed", "completed_with_failures"}:
                st.caption(
                    f"Backend: {run['execution_backend']} · stage: {run.get('remote_stage') or 'pending'} · "
                    "prediction bundles never contain reference structures."
                )
                if st.button("Sync / advance remote run", key=f"sync-remote-{run['id']}", use_container_width=True):
                    with st.spinner("Checking jobs and validating downloaded artifacts…"):
                        response = httpx.post(
                            f"{API_URL}/benchmarks/remote-agentic-runs/{run['id']}/sync",
                            timeout=900,
                        )
                    if response.is_success:
                        st.success(f"Run #{run['id']} synchronized.")
                        st.rerun()
                    else:
                        st.error(error_detail(response))
            if run.get("remote_jobs"):
                with st.expander(f"Remote job ledger · {len(run['remote_jobs'])}"):
                    st.dataframe(
                        pd.DataFrame(run["remote_jobs"])[
                            ["id", "stage", "backend", "status", "accelerator", "remote_ref", "error_message"]
                        ],
                        hide_index=True, use_container_width=True,
                    )
            if run["results"]:
                st.dataframe(pd.DataFrame(run["results"]), hide_index=True, use_container_width=True)
            if run.get("excluded_targets"):
                with st.expander(f"Excluded targets · {len(run['excluded_targets'])}"):
                    st.dataframe(pd.DataFrame(run["excluded_targets"]), hide_index=True, use_container_width=True)
            if run.get("agent_trace"):
                with st.expander("Agent decision trace"):
                    for index, step in enumerate(run["agent_trace"], 1):
                        st.markdown(f"{index}. **{step['agent']} · {step['action']}** — {step['detail']}")
            if run.get("llm_report"):
                with st.expander("Local reporting-agent interpretation"):
                    st.markdown(run["llm_report"])
                    st.caption("Generated only from persisted run facts; metric tables remain authoritative.")
            report_col, csv_col, _ = st.columns([1, 1, 4])
            report_col.link_button("Report", f"{API_URL}{run['report_url']}", use_container_width=True)
            csv_col.link_button("CSV", f"{API_URL}{run['csv_url']}", use_container_width=True)


def render_datasets() -> None:
    page_header(
        "Dataset governance",
        "Prepare leakage-aware RNA datasets.",
        "Import Stanford competition CSVs, validate coordinate coverage, and audit training structures against CASP temporal cutoffs.",
    )
    try:
        imports = api_get("/datasets/stanford").json()
    except httpx.HTTPError as exc:
        st.error(f"Could not load dataset imports: {exc}")
        return
    metric_strip([
        (str(len(imports)), "Saved imports"),
        (str(sum(item["target_count"] for item in imports)), "Benchmark targets"),
        (str(sum(item["temporal_leakage_count"] for item in imports)), "Leakage flags"),
    ])

    with st.container(border=True):
        section_intro(
            "Stanford RNA 3D Folding import",
            "Use CSV files downloaded from Kaggle. Files remain local; this importer does not redistribute competition data.",
        )
        with st.form("stanford-dataset-import"):
            name_col, competition_col, split_col = st.columns([2, 1, 1])
            dataset_name = name_col.text_input("Dataset name", value="CASP15 benchmark")
            competition = competition_col.selectbox("Competition", ["CASP15", "CASP16", "OTHER"])
            split = split_col.selectbox("Benchmark split", ["validation", "test", "train", "custom"])
            default_cutoff = "2022-05-27" if competition == "CASP15" else "2024-09-18" if competition == "CASP16" else ""
            cutoff = st.text_input(
                "Leakage cutoff · YYYY-MM-DD",
                value=default_cutoff,
                help="Training rows published after this date are flagged and must not be used for a leakage-safe benchmark.",
            )
            sequences_file = st.file_uploader(
                "Benchmark sequences CSV · required",
                type=["csv"], key="stanford-sequences",
                help="Usually validation_sequences.csv or test_sequences.csv.",
            )
            labels_file = st.file_uploader(
                "Benchmark labels CSV · optional for test split",
                type=["csv"], key="stanford-labels",
                help="Usually validation_labels.csv. Coordinates are validated but remain C1′ labels.",
            )
            training_file = st.file_uploader(
                "Training sequences CSV · optional leakage audit",
                type=["csv"], key="stanford-training",
                help="Upload train_sequences.csv to flag rows later than the selected cutoff.",
            )
            submitted = st.form_submit_button("Validate and create manifest", type="primary", use_container_width=True)
        if submitted:
            if not dataset_name.strip() or sequences_file is None:
                st.error("Dataset name and benchmark sequences CSV are required.")
            else:
                files = {
                    "sequences_file": (sequences_file.name, sequences_file.getvalue(), "text/csv"),
                }
                if labels_file is not None:
                    files["labels_file"] = (labels_file.name, labels_file.getvalue(), "text/csv")
                if training_file is not None:
                    files["training_file"] = (training_file.name, training_file.getvalue(), "text/csv")
                try:
                    response = httpx.post(
                        f"{API_URL}/datasets/stanford/import",
                        data={"name": dataset_name, "competition": competition, "split": split, "cutoff": cutoff},
                        files=files, timeout=REQUEST_TIMEOUT,
                    )
                    if response.is_success:
                        result = response.json()
                        if result["temporal_leakage_count"]:
                            st.warning(f"Manifest created with {result['temporal_leakage_count']} temporal leakage flags.")
                        else:
                            st.success("Leakage-aware dataset manifest created.")
                        st.rerun()
                    else:
                        st.error(error_detail(response))
                except httpx.HTTPError as exc:
                    st.error(f"Dataset import failed: {exc}")

    section_intro("Imported manifests", "Every manifest records targets, label coverage, checksum, cutoff, warnings, and leakage IDs.")
    if not imports:
        st.info("No dataset imported yet. Download the Stanford CSV files from Kaggle and add the CASP15 validation split above.")
    for item in imports:
        with st.container(border=True):
            columns = st.columns([3, 1, 1, 1])
            columns[0].markdown(f"**{item['name']}**  \n{item['competition']} · {item['split']} · cutoff {item.get('cutoff') or 'not set'}")
            columns[1].metric("Targets", item["target_count"])
            columns[2].metric("Labeled", item["labeled_target_count"])
            columns[3].metric("Leakage flags", item["temporal_leakage_count"])
            if item["warnings"]:
                for warning in item["warnings"]:
                    st.warning(warning)
            if item["leakage_target_ids"]:
                with st.expander("Flagged training targets"):
                    st.code("\n".join(item["leakage_target_ids"]), language="text")
            download_col, convert_col = st.columns([1, 2])
            download_col.link_button("Download manifest", f"{API_URL}{item['manifest_url']}", use_container_width=True)
            if convert_col.button(
                "Create C1′ benchmark targets", key=f"convert-dataset-{item['id']}",
                disabled=item["labeled_target_count"] == 0, use_container_width=True,
            ):
                response = httpx.post(
                    f"{API_URL}/datasets/stanford/{item['id']}/benchmarks",
                    json={"target_ids": [], "template_class": "sparse"},
                    timeout=REQUEST_TIMEOUT,
                )
                if response.is_success:
                    st.success(f"Created {len(response.json())} C1′ benchmark targets.")
                else:
                    st.error(error_detail(response))


def render_cached_evaluation_demo(payload: dict) -> None:
    """Render the offline RNA3DB showcase used during the course demo."""
    targets = payload.get("targets") or []
    records = payload.get("records") or []
    if not targets or not records:
        return

    section_intro(
        "Cached RNA3DB evaluation demo",
        "Two short RNA targets with persisted MSA, template-audit, four-model scores, and structure files.",
    )
    st.info(
        "Offline demo bundle · no model inference, Kaggle job, or LLM call is started from this view. "
        "All values below were retrieved once from the Phase-2 Drive artifacts and are read-only."
    )
    target_options = {
        f"{item['target_id']} · {item['pdb_id']} chain {item['chain']} · {item['length']} nt": item
        for item in targets
    }
    selector_col, condition_col = st.columns([2.2, 1], gap="large")
    with selector_col:
        selected_target = st.selectbox(
            "Cached target", list(target_options), key="cached-rna3db-target"
        )
    with condition_col:
        condition = st.radio(
            "Input condition",
            ["msa", "baseline"],
            format_func=lambda value: "Supplied MSA" if value == "msa" else "Sequence only",
            horizontal=True,
            key="cached-rna3db-condition",
        )
    target = target_options[selected_target]
    target_records = [
        item for item in records
        if item["target_id"] == target["target_id"] and item["condition"] == condition
    ]
    target_records = sorted(target_records, key=lambda item: payload.get("models", []).index(item["model"]))
    msa = target["msa"]
    scarcity = target["template_scarcity"]
    first_record = target_records[0] if target_records else {}

    st.code(f">{target['target_id']}\n{target['sequence']}", language="text")
    audit_cols = st.columns(4)
    audit_cols[0].metric("Template result", scarcity["label"])
    audit_cols[1].metric(
        "MSA depth",
        f"{msa['supplied_rows']} / {msa['full_rows']}" if condition == "msa" else "1",
        help="Supplied rows / available rows. Sequence-only is the baseline condition.",
    )
    audit_cols[2].metric("Neff80", f"{msa['neff80']:.2f}" if condition == "msa" else "—")
    audit_cols[3].metric(
        "Native C3′ coverage",
        f"{first_record.get('native_c3_coverage', 0):.1%}" if first_record else "—",
    )
    st.caption(
        f"RNA3DB release {target['release_date']} · {target['experimental_method']} · "
        f"{target['resolution_angstrom']:.1f} Å · input QA {msa['input_qa']}"
    )
    st.caption(f"Template audit: {scarcity['audit_result']}. {scarcity['caveat']}")

    table_rows = [
        {
            "Model": item["model"],
            "TM-score": item["tm_score"],
            "RMSD (Å)": item["rmsd_angstrom"],
            "Runtime (s)": item["runtime_seconds"],
            "Peak VRAM (MiB)": item["peak_vram_mib"],
            "lDDT": item["lddt"],
            "INF-ALL": item["inf_all"],
            "MSA rows": item["input_msa_depth"],
            "Status": item["evaluation_status"],
        }
        for item in target_records
    ]
    st.dataframe(
        pd.DataFrame(table_rows),
        hide_index=True,
        use_container_width=True,
        column_config={
            "TM-score": st.column_config.NumberColumn(format="%.3f"),
            "RMSD (Å)": st.column_config.NumberColumn(format="%.2f"),
            "Runtime (s)": st.column_config.NumberColumn(format="%.2f"),
            "Peak VRAM (MiB)": st.column_config.NumberColumn(format="%.0f"),
            "lDDT": st.column_config.NumberColumn(format="%.3f"),
            "INF-ALL": st.column_config.NumberColumn(format="%.3f"),
        },
    )

    st.markdown("**Predicted vs native structure cache**")
    native_text = read_cached_structure(target["native_pdb"])
    if not native_text:
        st.warning("The native PDB is missing from the local cache; metrics remain available.")
        return
    native_text = filter_pdb_chain(native_text, target["chain"])
    for item in target_records:
        predicted_text = read_cached_structure(item["predicted_pdb"])
        with st.container(border=True):
            st.markdown(f"**{item['model']}** · {condition} input · TM-score {item['tm_score']:.3f}")
            if not predicted_text:
                st.warning("Cached predicted PDB is missing for this model.")
                continue
            predicted_col, native_col = st.columns(2, gap="medium")
            with predicted_col:
                st.caption("Predicted structure")
                render_structure_viewer(predicted_text, height=360)
            with native_col:
                st.caption(f"Native RNA3DB reference · chain {target['chain']}")
                render_structure_viewer(native_text, height=360)

    with st.expander("Cached provenance and limitations"):
        st.markdown(
            "This panel is a presentation cache, not a new benchmark run. "
            "The scores, timing and VRAM fields come from the persisted Phase-2 records; "
            "the native structures are the RNA3DB/RCSB references and the prediction PDBs "
            "are the corresponding saved model outputs."
        )
        for source in payload.get("sources", []):
            st.markdown(f"- [{source['label']}]({source['url']}) · {source['kind']}")


def render_evaluation() -> None:
    page_header(
        "Structure assessment",
        "Measure prediction quality.",
        "Compare completed predictions with ground-truth PDB structures using transparent RNA-backbone metrics.",
    )
    cached_bundle = get_cached_evaluations()
    try:
        experiments = [
            item for item in api_get("/experiments").json()
            if item["status"] == "completed" and item.get("structure_url")
        ]
        evaluations = api_get("/evaluations").json()
        leaderboard = api_get("/evaluations/leaderboard").json()
    except httpx.HTTPError as exc:
        st.error(f"Could not load the evaluation workspace: {exc}")
        return
    metric_strip([
        (str(len(evaluations)), "Saved evaluations"),
        (str(len({item['model_name'] for item in evaluations})), "Compared models"),
        (str(len(experiments)), "Eligible experiments"),
        (str(len(cached_bundle.get("targets", []))), "Cached RNA3DB targets"),
    ])

    render_cached_evaluation_demo(cached_bundle)

    with st.container(border=True):
        section_intro(
            "New ground-truth comparison",
            "Select a completed run and upload its experimentally determined reference structure.",
        )
        if not experiments:
            st.info("Run a successful experiment before creating an evaluation.")
        else:
            experiment_labels = {
                f"#{item['id']} · {item['name']} · {item['model_name']} · {item['sequence_length']} nt": item["id"]
                for item in experiments
            }
            select_col, chain_col, atom_col = st.columns([3, 1, 1])
            with select_col:
                selected_experiment = st.selectbox(
                    "Completed experiment", list(experiment_labels)
                )
            with chain_col:
                reference_chain = st.text_input(
                    "Reference chain · optional", max_chars=4,
                    help="Leave blank to use the longest RNA chain.",
                )
            with atom_col:
                atom_name = st.selectbox(
                    "Representative atom", ["P", "C1'"],
                    help="Stanford competition labels use C1′; legacy PDB benchmarks use phosphorus (P).",
                )
            reference_file = st.file_uploader(
                "Ground-truth PDB structure", type=["pdb", "ent"],
                accept_multiple_files=False, key="evaluation-reference",
            )
            evaluate_clicked = st.button(
                "Evaluate structure", type="primary", use_container_width=True,
                disabled=reference_file is None,
            )
            if reference_file and evaluate_clicked:
                with st.spinner("Aligning RNA backbones and calculating metrics…"):
                    try:
                        response = httpx.post(
                            f"{API_URL}/evaluations",
                            data={
                                "experiment_id": experiment_labels[selected_experiment],
                                "reference_chain": reference_chain,
                                "atom_name": atom_name,
                            },
                            files={
                                "file": (
                                    reference_file.name,
                                    reference_file.getvalue(),
                                    "chemical/x-pdb",
                                )
                            },
                            timeout=REQUEST_TIMEOUT,
                        )
                        if response.is_success:
                            st.success(f"Evaluation #{response.json()['id']} completed.")
                            st.rerun()
                        else:
                            st.error(error_detail(response))
                    except httpx.HTTPError as exc:
                        st.error(f"Evaluation failed: {exc}")

    section_intro("Model leaderboard", "Aggregated scores across saved ground-truth comparisons.")
    if leaderboard:
        leaderboard_table = pd.DataFrame(leaderboard)
        display = leaderboard_table.rename(columns={
            "model_name": "Model",
            "atom_name": "Atom",
            "evaluation_count": "Evaluations",
            "average_rmsd": "Mean RMSD (Å)",
            "best_rmsd": "Best RMSD (Å)",
            "average_tm_score": "Mean TM-score",
            "average_p_lddt": "Mean local-distance",
            "average_gdt_ts": "Mean GDT-TS",
            "average_coverage": "Mean coverage",
        })
        st.dataframe(
            display, hide_index=True, use_container_width=True,
            column_config={
                "Mean RMSD (Å)": st.column_config.NumberColumn(format="%.3f"),
                "Best RMSD (Å)": st.column_config.NumberColumn(format="%.3f"),
                "Mean TM-score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Mean local-distance": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Mean GDT-TS": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f"),
                "Mean coverage": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.1%%"),
            },
        )
        st.bar_chart(leaderboard_table, x="model_name", y="average_rmsd", x_label="Model", y_label="Mean RMSD (Å)")
    else:
        st.markdown(
            '<div class="rna-empty">The leaderboard will appear after the first ground-truth comparison.</div>',
            unsafe_allow_html=True,
        )

    section_intro("Evaluation history", "Inspect metrics, limitations, and interactive structures.")
    if not evaluations:
        st.info("No evaluations have been saved yet.")
        return
    evaluation_labels = {
        f"#{item['id']} · {item['experiment_name']} vs {item['reference_filename']}": item
        for item in evaluations
    }
    selected_label = st.selectbox("Evaluation", list(evaluation_labels))
    item = evaluation_labels[selected_label]
    with st.container(border=True):
        score_columns = st.columns(6)
        score_columns[0].metric("RMSD", f"{item['rmsd']:.3f} Å")
        score_columns[1].metric("TM-score", "—" if item.get("tm_score") is None else f"{item['tm_score']:.3f}")
        score_columns[2].metric("Local-distance", f"{item['p_lddt']:.3f}")
        score_columns[3].metric("GDT-TS", f"{item['gdt_ts']:.3f}")
        score_columns[4].metric("Coverage", f"{item['coverage']:.1%}")
        score_columns[5].metric("Seq. identity", f"{item['sequence_identity']:.1%}")
        st.caption(
            f"{item['matched_atoms']} matched {item['atom_name']} atoms · predicted chain "
            f"{item['predicted_chain']} · reference chain {item['reference_chain']}"
        )
        action_columns = st.columns([1.2, 1.2, 4])
        action_columns[0].link_button(
            "Download report", f"{API_URL}{item['report_url']}", use_container_width=True
        )
        action_columns[1].link_button(
            "Reference PDB", f"{API_URL}{item['reference_structure_url']}", use_container_width=True
        )
        with st.expander("Metric interpretation and limitations"):
            for note in item["notes"]:
                st.markdown(f"- {note}")
        try:
            predicted_text = api_get(item["predicted_structure_url"]).text
            reference_text = api_get(item["reference_structure_url"]).text
            predicted_tab, reference_tab = st.tabs(["Predicted structure", "Reference structure"])
            with predicted_tab:
                render_structure_viewer(predicted_text)
            with reference_tab:
                render_structure_viewer(reference_text)
        except httpx.HTTPError as exc:
            st.warning(f"Structure preview is unavailable: {exc}")


st.sidebar.markdown(
    """
    <div class="rna-brand">
      <div class="rna-brand-mark">🧬</div>
      <div><div class="rna-brand-title">RNA-Agent</div><div class="rna-brand-subtitle">Research workspace</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)
page = st.sidebar.radio(
    "Workspace", ["Chat", "PDB Search", "Experiments", "Benchmarks", "Evaluation"],
    label_visibility="collapsed",
)
health = get_health()
online = health.get("status") == "ok"
st.sidebar.markdown(
    f"""
    <div class="rna-sidebar-status">
      <div><span class="rna-status-dot{' offline' if not online else ''}"></span>{'System ready' if online else 'API offline'}</div>
      <div>Phase {escape(str(health.get('phase', '—')))} · {'Groq connected' if health.get('llm_configured') else 'Local mode'}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if page == "Chat":
    render_chat()
elif page == "PDB Search":
    render_pdb_search()
elif page == "Experiments":
    render_experiments()
elif page == "Benchmarks":
    render_benchmarks()
else:
    render_evaluation()
