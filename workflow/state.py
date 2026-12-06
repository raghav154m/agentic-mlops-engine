import operator
from typing import Annotated, Any, Dict, List, Optional, TypedDict


class MLOpsState(TypedDict, total=False):
    """Shared state passed between the LangGraph nodes for one run."""
    # Inputs
    dataset_path: str
    target_column: str
    # Set up by the profiler
    run_dir: str                    # runs/<timestamp>-<id>/: every file this run writes
    problem_type: str               # "classification" | "regression", decided in code
    sandbox: str                    # "docker" | "process": where generated code runs
    profile: Dict[str, Any]
    # Agents
    strategy: Dict[str, Any]        # validated agents.schemas.Strategy, as a dict
    require_approval: bool          # pause after planning for a person to approve the strategy
    strategy_approved: bool
    review_feedback: Optional[str]  # reviewer's reason for rejecting the last strategy
    generated_code: str
    script_path: str
    # Sandbox results
    execution_status: bool
    stdout: str
    stderr: str
    error_logs: Optional[str]
    metrics: Optional[Dict[str, Any]]
    retry_count: int
    # Every failed attempt is appended here, so the debugger can see what already failed.
    attempt_history: Annotated[List[Dict[str, Any]], operator.add]
    # Exporter
    report_path: str
