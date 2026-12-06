import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

HARNESS_PATH = Path(__file__).resolve().parent / "harness.py"
REQUIRED_FUNCTIONS = ("load_data", "build_pipeline")
DEFAULT_TIMEOUT = 120


def execute_script(
    script_path: str,
    args: Sequence[str] = (),
    cwd: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Tuple[bool, str, str]:
    """Run a Python script in a separate process with a timeout.

    Returns (succeeded, stdout, stderr). Note: this is process isolation only;
    the script has the same file and network access as the caller.
    """
    if not Path(script_path).exists():
        return False, "", f"Script not found at path: {script_path}"
    try:
        process = subprocess.run(
            [sys.executable, str(script_path), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
        )
        return process.returncode == 0, process.stdout, process.stderr
    except subprocess.TimeoutExpired:
        return False, "", f"Execution timed out after {timeout} seconds."
    except Exception as e:  # noqa: BLE001 - report any launch failure to the debugger
        return False, "", str(e)


def check_generated_code(code: str) -> Optional[str]:
    """Cheap static checks before running anything. Returns an error message or None."""
    stripped = (code or "").strip()
    if stripped in ("", "...", "…") or len(stripped.splitlines()) < 8:
        return "ValidationError: Generated code is incomplete or contains only placeholders ('...')."
    try:
        tree = ast.parse(stripped)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno}): {e.text!r}"
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in REQUIRED_FUNCTIONS if name not in defined]
    if missing:
        return f"ValidationError: pipeline.py must define these functions at top level: {', '.join(missing)}."
    return None


def run_pipeline(run_dir: str, problem_type: str, timeout: int = DEFAULT_TIMEOUT) -> Tuple[bool, str, str, Optional[dict]]:
    """Check pipeline.py, run the evaluation harness on it and verify the outputs.

    Returns (succeeded, stdout, stderr, metrics). Success means the harness
    exited cleanly AND wrote a readable metrics.json AND a non-empty model.joblib.
    """
    run = Path(run_dir)
    code = (run / "pipeline.py").read_text(encoding="utf-8") if (run / "pipeline.py").exists() else ""
    problem = check_generated_code(code)
    if problem:
        return False, "", problem, None

    # Fresh copy of the harness each attempt, and no stale outputs from a previous attempt.
    shutil.copy(HARNESS_PATH, run / "evaluate.py")
    for name in ("metrics.json", "model.joblib"):
        (run / name).unlink(missing_ok=True)

    ok, stdout, stderr = execute_script(
        str(run / "evaluate.py"), args=["--problem-type", problem_type], cwd=str(run), timeout=timeout
    )
    if not ok:
        return False, stdout, stderr, None

    metrics_path, model_path = run / "metrics.json", run / "model.joblib"
    if not model_path.exists() or model_path.stat().st_size == 0:
        return False, stdout, "ValidationError: the run finished but model.joblib was not written.", None
    try:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        return False, stdout, f"ValidationError: metrics.json is missing or unreadable ({e}).", None
    return True, stdout, stderr, metrics
