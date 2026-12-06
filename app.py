"""Streamlit front end: pick or upload a CSV, watch the agents work, review the plan, inspect the results.

Run with: streamlit run app.py
"""
import difflib
import os
import uuid
from pathlib import Path

import pandas as pd
import streamlit as st
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from runner.sandbox import docker_available
from workflow.graph import build_mlops_graph, initial_state

ROOT = Path(__file__).resolve().parent
UPLOAD_DIR = ROOT / "uploads"
SAMPLES = {
    "Customer churn (classification)": (ROOT / "data" / "sample_dataset.csv", "churn"),
    "House prices (regression)": (ROOT / "data" / "sample_regression.csv", "price_lakhs"),
}
STEP_NAMES = {
    "profiler_node": "Profile the data",
    "strategy_node": "Plan the pipeline",
    "review_node": "Review the plan",
    "coder_node": "Write load_data",
    "sandbox_node": "Evaluate in the sandbox",
    "debugger_node": "Fix the code",
    "exporter_node": "Write the report",
}
ENCODING_NAMES = {"onehot": "one-hot", "ordinal": "ordinal"}
METRIC_NAMES = {"balanced_accuracy": "Balanced accuracy", "r2": "R²"}
OUTPUT_FILES = [
    ("pipeline.py", "text/x-python"),
    ("evaluate.py", "text/x-python"),
    ("metrics.json", "application/json"),
    ("model.joblib", "application/octet-stream"),
    ("summary_report.pdf", "application/pdf"),
]


# --- Helpers (plain functions, so they are easy to test) ----------------------

def describe_step(node: str, update: dict) -> str:
    """One line for the progress log, from a node's state update."""
    update = update or {}
    if node == "profiler_node":
        shape = update.get("profile", {}).get("dataset_shape", {})
        return (f"Profiled {shape.get('rows')} rows × {shape.get('columns')} columns: "
                f"a **{update.get('problem_type')}** task. Code will run in: {update.get('sandbox')}.")
    if node == "strategy_node":
        strategy = update.get("strategy", {})
        models = ", ".join(c["algorithm"] for c in strategy.get("candidate_models", []))
        return f"Planned the pipeline. Candidate models: {models}."
    if node == "review_node":
        return "Plan approved." if update.get("strategy_approved") else "Plan rejected; asking for a new one."
    if node == "coder_node":
        return "Wrote `load_data` for the plan."
    if node == "sandbox_node":
        if update.get("execution_status"):
            metrics = update.get("metrics") or {}
            primary = metrics.get("primary_metric")
            return (f"Evaluated with nested CV: {metric_name(primary)} {metrics.get('model', {}).get(primary)} "
                    f"vs. baseline {metrics.get('baseline', {}).get(primary)}.")
        error = last_line(update.get("stderr", ""))
        return f"The code failed: `{error}`"
    if node == "debugger_node":
        return f"Debugger rewrote the code (retry {update.get('retry_count')})."
    if node == "exporter_node":
        return "Wrote the PDF report."
    return STEP_NAMES.get(node, node)


def metric_name(metric: str) -> str:
    return METRIC_NAMES.get(metric, metric)


def error_tail(text: str, lines: int = 12) -> str:
    """The end of a traceback, where the actual error is."""
    kept = (text or "").strip().splitlines()[-lines:]
    return "\n".join(kept)


def last_line(text: str) -> str:
    lines = [line for line in (text or "").strip().splitlines() if line.strip()]
    return lines[-1][:200] if lines else ""


def code_diff(before: str, after: str) -> str:
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile="before", tofile="after", n=2,
    )) or "(no change)"


def candidates_table(metrics: dict) -> pd.DataFrame:
    primary = metrics["primary_metric"]
    picks = metrics.get("picks_per_outer_fold", [])
    seconds = metrics.get("seconds", {})
    rows = []
    for name, scores in metrics.get("candidates", {}).items():
        rows.append({
            "Model": name,
            metric_name(primary): scores.get(primary),
            "Picked in folds": f"{picks.count(name)}/{len(picks)}",
            "Seconds": seconds.get(name),
            "Selected": "✓" if name == metrics.get("estimator") else "",
        })
    return pd.DataFrame(rows).sort_values(metric_name(primary), ascending=False)


def uploads_allowed() -> bool:
    """Uploaded data steers the LLM, so only accept it when the generated code runs in a container."""
    return docker_available() or os.getenv("ALLOW_UNSANDBOXED_UPLOADS") == "1"


def save_upload(uploaded) -> Path:
    """Each upload gets its own folder, so two visitors' files never collide."""
    folder = UPLOAD_DIR / uuid.uuid4().hex[:12]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / Path(uploaded.name).name
    path.write_bytes(uploaded.getbuffer())
    return path


# --- Running the graph -------------------------------------------------------

def start_run(dataset_path: Path, target: str, review: bool, api_key: str) -> None:
    configurable = {"thread_id": uuid.uuid4().hex}
    if api_key:
        configurable["groq_api_key"] = api_key  # per run, never stored in state or os.environ
    st.session_state.run = {
        "app": build_mlops_graph(checkpointer=InMemorySaver()),
        "config": {"configurable": configurable},
        "log": [],
        "final": None,
        "interrupt": None,
        "error": None,
    }
    advance(initial_state(str(dataset_path), target, require_approval=review))


def advance(payload) -> None:
    """Stream the graph until it finishes or pauses for review, showing each step as it happens."""
    run = st.session_state.run
    run["interrupt"] = None
    with st.status("The agents are working…", expanded=True) as status:
        for line in run["log"]:
            st.markdown(f"✓ {line}")
        try:
            for chunk in run["app"].stream(payload, run["config"], stream_mode="updates"):
                for node, update in chunk.items():
                    if node == "__interrupt__":
                        run["interrupt"] = update[0].value
                        continue
                    line = describe_step(node, update)
                    run["log"].append(line)
                    st.markdown(f"✓ {line}")
        except Exception as e:  # noqa: BLE001 - show any failure (bad key, invalid plan) in the app
            run["error"] = f"{type(e).__name__}: {e}"
            status.update(label="The run stopped with an error", state="error")
            return
        if run["interrupt"]:
            status.update(label="Waiting for you to review the plan", state="running", expanded=False)
        else:
            run["final"] = run["app"].get_state(run["config"]).values
            ok = run["final"].get("execution_status")
            status.update(label="Done" if ok else "The pipeline failed", state="complete" if ok else "error",
                          expanded=False)


# --- Rendering ---------------------------------------------------------------

def render_strategy(strategy: dict) -> None:
    st.markdown(f"_{strategy.get('rationale', '')}_")
    left, right = st.columns(2)
    with left:
        st.markdown("**Preparation**")
        st.markdown(
            f"- Drop: {', '.join(strategy.get('columns_to_drop', [])) or 'nothing extra'}\n"
            f"- Text to numbers: {', '.join(strategy.get('text_number_columns', [])) or 'none'}\n"
            f"- Numeric columns: fill gaps with the {strategy.get('numeric_imputation')}, "
            f"{strategy.get('numeric_scaling')} scaling\n"
            f"- Categories: {ENCODING_NAMES.get(strategy.get('categorical_encoding'), '')} encoding"
        )
        for step in strategy.get("feature_engineering", []):
            st.markdown(f"- New feature `{step['name']}`: {step['description']}")
    with right:
        st.markdown("**Models to compare**")
        for c in strategy.get("candidate_models", []):
            st.markdown(f"- **{c['algorithm']}**: {c['reason']}")
    for warning in strategy.get("warnings", []):
        st.warning(warning)


def render_review(value: dict) -> None:
    st.subheader("Review the plan")
    st.caption("Nothing has been written or run yet. Approve the plan, or say what to change.")
    render_strategy(value["strategy"])
    approve, _ = st.columns([1, 3])
    if approve.button("Approve and continue", type="primary"):
        advance(Command(resume={"approved": True}))
        st.rerun()
    feedback = st.text_input("What should change?", placeholder="e.g. Try simpler, more interpretable models")
    if st.button("Ask for a new plan", disabled=not feedback.strip()):
        advance(Command(resume={"approved": False, "feedback": feedback.strip()}))
        st.rerun()


def render_self_healing(final: dict) -> None:
    history = final.get("attempt_history", [])
    if not history:
        st.caption("The generated code worked on the first try.")
        return
    codes = [a.get("code", "") for a in history] + [final.get("generated_code", "")]
    for i, attempt in enumerate(history):
        with st.expander(f"Attempt {attempt['attempt']} failed: {last_line(attempt.get('error', ''))}"):
            if i + 1 < len(codes) and attempt.get("code"):
                st.markdown("**What the debugger changed**")
                st.code(code_diff(codes[i], codes[i + 1]), language="diff")
            st.markdown("**The error it was fixing** (end of the traceback)")
            st.code(error_tail(attempt.get("error", "")), language="text")


def render_results(final: dict) -> None:
    run_dir = Path(final.get("run_dir", "."))
    metrics = final.get("metrics") or {}

    if not final.get("execution_status"):
        st.error(f"No working pipeline after {final.get('retry_count', 0)} debugger retries.")
        render_self_healing(final)
        return

    primary = metrics["primary_metric"]
    label = metric_name(primary)
    if metrics.get("beats_baseline"):
        st.success(f"A working pipeline that beats the baseline: **{metrics['estimator']}**.")
    else:
        st.warning("The pipeline works, but the model does not clearly beat the baseline. Treat it with caution.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"Model: {label}", metrics["model"][primary],
              delta=round(metrics["model"][primary] - metrics["baseline"][primary], 4))
    c2.metric(f"Baseline: {label}", metrics["baseline"][primary])
    c3.metric("Rows × features", f"{metrics['rows']} × {metrics['features']}")
    c4.metric("Debugger retries", final.get("retry_count", 0))
    st.caption("Scores come from nested cross-validation, so choosing the best model doesn't inflate them.")

    tabs = st.tabs(["Models", "Plan", "Self-healing", "Code", "All metrics", "Downloads"])
    with tabs[0]:
        st.dataframe(candidates_table(metrics), hide_index=True, width="stretch")
        st.caption(f"{label} from the inner cross-validation, averaged over the outer folds. The final "
                   "model is the one picked in the most folds, refitted on all rows.")
    with tabs[1]:
        render_strategy(final.get("strategy", {}))
    with tabs[2]:
        render_self_healing(final)
    with tabs[3]:
        st.code((run_dir / "pipeline.py").read_text(encoding="utf-8"), language="python")
    with tabs[4]:
        st.json(metrics)
    with tabs[5]:
        cols = st.columns(len(OUTPUT_FILES))
        for col, (name, mime) in zip(cols, OUTPUT_FILES):
            path = run_dir / name
            if path.exists():
                col.download_button(name, data=path.read_bytes(), file_name=name, mime=mime, width="stretch")


# --- Page --------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Agentic MLOps Engine", page_icon="⚡", layout="wide")
    st.session_state.setdefault("run", None)

    st.title("Agentic MLOps Engine")
    st.markdown("Give it a CSV and a target column. LLM agents plan a scikit-learn pipeline, write the code, "
                "run it in a sandbox, fix it if it breaks, and compare models honestly against a baseline.")

    with st.sidebar:
        st.header("1. Data")
        options = ["Use a sample", "Upload a CSV"] if uploads_allowed() else ["Use a sample"]
        source = st.radio("Dataset", options, horizontal=True)
        if not uploads_allowed():
            st.caption("Uploads are off here: without Docker, generated code isn't isolated, so only "
                       "the bundled samples can be used. Run the app locally with Docker to upload your own CSV.")
        dataset_path, default_target = None, None
        if source == "Use a sample":
            choice = st.selectbox("Sample", list(SAMPLES))
            dataset_path, default_target = SAMPLES[choice]
        else:
            uploaded = st.file_uploader("CSV file", type=["csv"])
            if uploaded is not None:
                key = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("upload_key") != key:
                    st.session_state.upload_key = key
                    st.session_state.upload_path = save_upload(uploaded)
                dataset_path = st.session_state.upload_path

        target = None
        if dataset_path:
            df = pd.read_csv(dataset_path)
            columns = list(df.columns)
            target = st.selectbox("Target column", columns,
                                  index=columns.index(default_target) if default_target in columns else len(columns) - 1)

        st.header("2. Options")
        review = st.checkbox("Let me review the plan before any code is written")
        env_key = os.getenv("GROQ_API_KEY", "")
        api_key = st.text_input(
            "Groq API key", type="password",
            placeholder="Using the key from .env" if env_key else "gsk_…",
            help="Free at console.groq.com/keys. Used only for this run; never stored.",
        ).strip()
        if not docker_available():
            st.warning("Docker isn't running here, so generated code runs as a plain process without isolation.")
        else:
            st.caption("Generated code runs in an isolated Docker container.")

        can_run = bool(dataset_path and target and (api_key or env_key))
        if st.button("Run the agents", type="primary", disabled=not can_run, width="stretch"):
            # Started below, in the main area, so the live progress shows there.
            st.session_state.pending = (Path(dataset_path), target, review, api_key)
        if not (api_key or env_key):
            st.caption("Enter a Groq API key to run.")

    pending = st.session_state.pop("pending", None)
    if pending:
        start_run(*pending)
        st.rerun()

    if dataset_path and st.session_state.run is None:
        with st.expander("Data preview", expanded=True):
            st.dataframe(df.head(20), width="stretch")

    run = st.session_state.run
    if run is None:
        st.info("Choose a dataset and a target in the sidebar, then run the agents.")
        return

    with st.expander("What the agents did", expanded=run["final"] is None and not run["interrupt"]):
        for line in run["log"]:
            st.markdown(f"✓ {line}")
    if run["error"]:
        st.error(run["error"])
    elif run["interrupt"]:
        render_review(run["interrupt"])
    elif run["final"]:
        render_results(run["final"])


main()
