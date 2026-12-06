import argparse
import uuid
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agents.code_generator import CodeGeneratorAgent
from agents.debugger_agent import DebuggerAgent
from agents.strategy_agent import StrategyAgent
from exporter.report_generator import generate_pdf_report
from profiler.dataset_profiler import DatasetProfiler
from runner.sandbox import run_pipeline, sandbox_backend
from workflow.state import MLOpsState

RUNS_DIR = Path("runs")
PREPROCESSING_KEYS = ("numeric_imputation", "numeric_scaling", "categorical_encoding")
MAX_RETRIES = 3


def new_run_dir() -> str:
    """One folder per run, so parallel or repeated runs never overwrite each other."""
    run_dir = RUNS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return str(run_dir.resolve())


def make_agent(agent_class, config: RunnableConfig):
    """Create an agent with the run's API key, if one was given.

    The key travels in the run's config (config={"configurable": {"groq_api_key": ...}}),
    never in the graph state, the checkpointer or os.environ, so on a shared web server
    one visitor's key can't reach another visitor's run or the generated code.
    """
    key = (config or {}).get("configurable", {}).get("groq_api_key")
    return agent_class(api_key=key) if key else agent_class()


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


def strategy_node(state: MLOpsState, config: RunnableConfig) -> dict:
    print("\n🧠 [Node 2: Strategy Agent] Formulating data transformation plan...")
    strategy = make_agent(StrategyAgent, config).generate_strategy(
        dataset_profile=state["profile"],
        target_column=state["target_column"],
        problem_type=state["problem_type"],
        feedback=state.get("review_feedback"),
        previous=state.get("strategy"),
    )
    models = ", ".join(c["algorithm"] for c in strategy["candidate_models"])
    print(f"   Candidate models: {models}")
    print(f"   Rationale: {strategy['rationale']}")
    for warning in strategy.get("warnings", []):
        print(f"   ⚠️ {warning}")
    return {"strategy": strategy, "review_feedback": None}


def review_node(state: MLOpsState) -> dict:
    """Optionally pause for a person to approve the strategy before any code is written.

    Uses LangGraph's interrupt(): the graph's state is checkpointed and the run
    resumes with Command(resume={"approved": bool, "feedback": str}).
    """
    if not state.get("require_approval"):
        return {"strategy_approved": True}
    decision = interrupt({"strategy": state["strategy"], "problem_type": state["problem_type"]})
    if decision.get("approved"):
        print("✅ Strategy approved by reviewer.")
        return {"strategy_approved": True}
    print(f"↩️ Strategy rejected. Feedback: {decision.get('feedback')}")
    return {"strategy_approved": False, "review_feedback": decision.get("feedback") or "Try a different plan."}


def coder_node(state: MLOpsState, config: RunnableConfig) -> dict:
    print("\n💻 [Node 3: Coder Agent] Writing pipeline.py...")
    coder = make_agent(CodeGeneratorAgent, config)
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
        state["run_dir"], state["problem_type"],
        candidates=[c["algorithm"] for c in state["strategy"]["candidate_models"]],
        dataset_path=state["dataset_path"], backend=state.get("sandbox"),
        preprocessing={k: state["strategy"][k] for k in PREPROCESSING_KEYS},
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
        "attempt_history": [{"attempt": attempt, "error": stderr, "code": state.get("generated_code", "")}],
    }


def debugger_node(state: MLOpsState, config: RunnableConfig) -> dict:
    current_retry = state.get("retry_count", 0) + 1
    print(f"\n🛠️ [Node 5: Self-Healing Debugger] Diagnosing error & patching code (retry #{current_retry})...")
    debugger = make_agent(DebuggerAgent, config)
    history = state.get("attempt_history", [])
    fixed_code = debugger.fix_code(
        broken_code=state["generated_code"],
        error_logs=state["error_logs"],
        dataset_path=state["dataset_path"],
        target_column=state["target_column"],
        problem_type=state["problem_type"],
        identifier_columns=identifier_columns(state),
        previous_attempts=history[:-1],  # the latest attempt is already shown as the current error
        strategy=state["strategy"],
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

def route_after_review(state: MLOpsState) -> str:
    return "coder_node" if state.get("strategy_approved") else "strategy_node"


def route_after_sandbox(state: MLOpsState) -> str:
    if state.get("execution_status"):
        return "exporter_node"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        print("\n⚠️ Maximum retry limit reached. Skipping exporter.")
        return END
    return "debugger_node"


# --- Build the graph ---

def build_mlops_graph(checkpointer=None):
    """Compile the workflow. Pass a checkpointer (e.g. InMemorySaver()) to enable
    pausing for strategy approval; invoke it then with config={"configurable": {"thread_id": ...}}."""
    builder = StateGraph(MLOpsState)

    builder.add_node("profiler_node", profiler_node)
    builder.add_node("strategy_node", strategy_node)
    builder.add_node("review_node", review_node)
    builder.add_node("coder_node", coder_node)
    builder.add_node("sandbox_node", sandbox_node)
    builder.add_node("debugger_node", debugger_node)
    builder.add_node("exporter_node", exporter_node)

    builder.add_edge(START, "profiler_node")
    builder.add_edge("profiler_node", "strategy_node")
    builder.add_edge("strategy_node", "review_node")
    builder.add_conditional_edges(
        "review_node", route_after_review, {"coder_node": "coder_node", "strategy_node": "strategy_node"}
    )
    builder.add_edge("coder_node", "sandbox_node")
    builder.add_conditional_edges(
        "sandbox_node",
        route_after_sandbox,
        {"debugger_node": "debugger_node", "exporter_node": "exporter_node", END: END},
    )
    builder.add_edge("debugger_node", "sandbox_node")
    builder.add_edge("exporter_node", END)
    return builder.compile(checkpointer=checkpointer)


def initial_state(dataset_path: str, target_column: str, require_approval: bool = False) -> MLOpsState:
    return {"dataset_path": dataset_path, "target_column": target_column, "retry_count": 0,
            "attempt_history": [], "require_approval": require_approval}


def show_strategy(strategy: dict) -> None:
    print("\n" + "-" * 60)
    print("📋 Proposed strategy")
    print("-" * 60)
    print(f"Drop columns:        {strategy['columns_to_drop'] or 'none'}")
    print(f"Text -> number:      {strategy['text_number_columns'] or 'none'}")
    print(f"Numeric:             impute {strategy['numeric_imputation']}, scale {strategy['numeric_scaling']}")
    print(f"Categorical:         {strategy['categorical_encoding']} encoding")
    for step in strategy["feature_engineering"]:
        print(f"New feature:         {step['name']}: {step['description']}")
    for c in strategy["candidate_models"]:
        print(f"Candidate model:     {c['algorithm']}: {c['reason']}")
    print(f"Rationale:           {strategy['rationale']}")
    print("-" * 60)


def run_with_review(app, state: MLOpsState, config: dict) -> dict:
    """Run the graph, asking on the terminal whenever it pauses for strategy approval."""
    result = app.invoke(state, config)
    while result.get("__interrupt__"):
        show_strategy(result["__interrupt__"][0].value["strategy"])
        answer = input("Approve this strategy? [y = approve / anything else = feedback for a new plan]: ").strip()
        decision = {"approved": True} if answer.lower() in ("y", "yes") else {"approved": False, "feedback": answer}
        result = app.invoke(Command(resume=decision), config)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the agentic MLOps workflow on a CSV file.")
    parser.add_argument("--data", default="data/sample_dataset.csv", help="Path to the CSV file")
    parser.add_argument("--target", default="churn", help="Name of the target column")
    parser.add_argument("--review", action="store_true", help="Approve the strategy before any code is written")
    args = parser.parse_args()

    print("🚀 Starting Agentic MLOps workflow...")
    app = build_mlops_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    final = run_with_review(app, initial_state(args.data, args.target, args.review), config)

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
