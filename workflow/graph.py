import argparse
import uuid
from datetime import datetime
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from agents.code_generator import CodeGeneratorAgent
from agents.debugger_agent import DebuggerAgent
from agents.strategy_agent import StrategyAgent
from exporter.report_generator import generate_pdf_report
from profiler.dataset_profiler import DatasetProfiler
from runner.sandbox import run_pipeline, sandbox_backend
from workflow.state import MLOpsState

RUNS_DIR = Path("runs")
MAX_RETRIES = 3


def new_run_dir() -> str:
    """One folder per run, so parallel or repeated runs never overwrite each other."""
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return str(run_dir.resolve())


def identifier_columns(state: MLOpsState) -> list[str]:
    return [c for c, info in state["profile"]["columns"].items() if info.get("is_identifier")]


# --- Node definitions ---

def profiler_node(state: MLOpsState) -> dict:
    print("\n🔍 [Node 1: Profiler] Analyzing dataset statistics...")
    dataset_path = str(Path(state["dataset_path"]).resolve())
    profile = DatasetProfiler(dataset_path).generate_profile(target_column=state["target_column"])
    problem_type = profile["target"]["problem_type"]
    run_dir = state.get("run_dir") or new_run_dir()
    sandbox = state.get("sandbox") or sandbox_backend()
    print(f"   Problem type: {problem_type}  |  Sandbox: {sandbox}  |  Run folder: {run_dir}")
    return {"dataset_path": dataset_path, "profile": profile, "problem_type": problem_type,
            "run_dir": run_dir, "sandbox": sandbox}


def strategy_node(state: MLOpsState) -> dict:
    print("\n🧠 [Node 2: Strategy Agent] Formulating data transformation plan...")
    strategy = StrategyAgent().generate_strategy(
        dataset_profile=state["profile"],
        target_column=state["target_column"],
        problem_type=state["problem_type"],
    )
    return {"strategy": strategy}


def coder_node(state: MLOpsState) -> dict:
    print("\n💻 [Node 3: Coder Agent] Writing pipeline.py...")
    coder = CodeGeneratorAgent()
    code = coder.generate_code(
        dataset_path=state["dataset_path"],
        target_column=state["target_column"],
        problem_type=state["problem_type"],
        profile=state["profile"],
        strategy=state["strategy"],
    )
    script_path = coder.save_script(code, str(Path(state["run_dir"]) / "pipeline.py"))
    return {"generated_code": code, "script_path": script_path}


def sandbox_node(state: MLOpsState) -> dict:
    attempt = state.get("retry_count", 0) + 1
    print(f"\n⚙️ [Node 4: Sandbox Runner] Evaluating pipeline.py (attempt {attempt})...")
    success, stdout, stderr, metrics = run_pipeline(
        state["run_dir"], state["problem_type"], dataset_path=state["dataset_path"], backend=state.get("sandbox")
    )

    if success:
        print("✅ Pipeline trained and evaluated successfully.")
        print(stdout)
        if not metrics.get("beats_baseline"):
            print("⚠️ Warning: the model does not beat the baseline. Treat these results with caution.")
        return {"execution_status": True, "stdout": stdout, "stderr": stderr, "error_logs": None, "metrics": metrics}

    print("❌ Run failed:")
    print(stderr)
    return {
        "execution_status": False,
        "stdout": stdout,
        "stderr": stderr,
        "error_logs": stderr,
        "metrics": None,
        "attempt_history": [{"attempt": attempt, "error": stderr}],
    }


def debugger_node(state: MLOpsState) -> dict:
    current_retry = state.get("retry_count", 0) + 1
    print(f"\n🛠️ [Node 5: Self-Healing Debugger] Diagnosing error & patching code (retry #{current_retry})...")
    debugger = DebuggerAgent()
    history = state.get("attempt_history", [])
    fixed_code = debugger.fix_code(
        broken_code=state["generated_code"],
        error_logs=state["error_logs"],
        dataset_path=state["dataset_path"],
        target_column=state["target_column"],
        problem_type=state["problem_type"],
        identifier_columns=identifier_columns(state),
        previous_attempts=history[:-1],  # the latest attempt is already shown as the current error
    )
    script_path = debugger.save_script(fixed_code, state["script_path"])
    return {"generated_code": fixed_code, "script_path": script_path, "retry_count": current_retry}


def exporter_node(state: MLOpsState) -> dict:
    print("\n📦 [Node 6: Exporter] Writing the PDF report...")
    report_path = generate_pdf_report(
        output_path=str(Path(state["run_dir"]) / "summary_report.pdf"),
        dataset_path=state["dataset_path"],
        target_column=state["target_column"],
        profile=state.get("profile", {}),
        strategy=state.get("strategy", {}),
        metrics=state.get("metrics") or {},
        execution_status=state.get("execution_status", False),
        retries_used=state.get("retry_count", 0),
    )
    print(f"✅ Run folder: {state['run_dir']}")
    print("   pipeline.py, evaluate.py, model.joblib, metrics.json, summary_report.pdf")
    return {"report_path": report_path}


# --- Conditional routing ---

def route_after_sandbox(state: MLOpsState) -> str:
    if state.get("execution_status"):
        return "exporter_node"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        print("\n⚠️ Maximum retry limit reached. Skipping exporter.")
        return END
    return "debugger_node"


# --- Build the graph ---

def build_mlops_graph():
    builder = StateGraph(MLOpsState)

    builder.add_node("profiler_node", profiler_node)
    builder.add_node("strategy_node", strategy_node)
    builder.add_node("coder_node", coder_node)
    builder.add_node("sandbox_node", sandbox_node)
    builder.add_node("debugger_node", debugger_node)
    builder.add_node("exporter_node", exporter_node)

    builder.add_edge(START, "profiler_node")
    builder.add_edge("profiler_node", "strategy_node")
    builder.add_edge("strategy_node", "coder_node")
    builder.add_edge("coder_node", "sandbox_node")
    builder.add_conditional_edges(
        "sandbox_node",
        route_after_sandbox,
        {"debugger_node": "debugger_node", "exporter_node": "exporter_node", END: END},
    )
    builder.add_edge("debugger_node", "sandbox_node")
    builder.add_edge("exporter_node", END)
    return builder.compile()


def initial_state(dataset_path: str, target_column: str) -> MLOpsState:
    return {"dataset_path": dataset_path, "target_column": target_column, "retry_count": 0, "attempt_history": []}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the agentic MLOps workflow on a CSV file.")
    parser.add_argument("--data", default="data/sample_dataset.csv", help="Path to the CSV file")
    parser.add_argument("--target", default="churn", help="Name of the target column")
    args = parser.parse_args()

    print("🚀 Starting Agentic MLOps workflow...")
    final = build_mlops_graph().invoke(initial_state(args.data, args.target))

    print("\n" + "=" * 45)
    print("🏁 Workflow summary")
    print("=" * 45)
    if not final.get("execution_status"):
        print(f"Final status: FAILED ❌ after {final.get('retry_count', 0)} retries")
    else:
        m = final["metrics"]
        primary = m["primary_metric"]
        print("Final status: SUCCESS ✅")
        print(f"{primary}: model {m['model'][primary]} vs baseline {m['baseline'][primary]}"
              f"  ({'beats' if m['beats_baseline'] else 'does NOT beat'} baseline)")
        print(f"Retries used: {final.get('retry_count', 0)}  |  Outputs: {final['run_dir']}")
