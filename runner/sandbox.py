"""Running LLM-generated code safely.

Two backends:

* ``docker`` (default when Docker is available): each run happens in a fresh
  container with no network, a read-only filesystem, CPU/memory/process limits,
  no Linux capabilities and no environment variables from the host, so the
  generated code cannot reach the internet, read your API key or touch files
  outside its run folder. The dataset is mounted read-only.
* ``process``: a plain subprocess with a timeout. Fast and dependency-free,
  but the code has the same access as you. Meant for development and tests.

Choose with the SANDBOX environment variable: ``docker``, ``process`` or
``auto`` (the default: Docker if it is running, otherwise process with a warning).
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence, Tuple

HARNESS_PATH = Path(__file__).resolve().parent / "harness.py"
DOCKER_DIR = Path(__file__).resolve().parent.parent / "docker"
REQUIRED_FUNCTIONS = ("load_data",)
DEFAULT_TIMEOUT = int(os.getenv("SANDBOX_TIMEOUT", "300"))  # seconds per evaluation

DEFAULT_IMAGE = "agentic-mlops-sandbox:latest"
CONTAINER_WORKDIR = "/work"


def sandbox_image() -> str:
    return os.getenv("SANDBOX_IMAGE", DEFAULT_IMAGE)


# --- Backend selection -------------------------------------------------------

@lru_cache(maxsize=1)
def docker_available() -> bool:
    """True if the docker CLI exists and the daemon answers."""
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=15).returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


def sandbox_backend() -> str:
    choice = os.getenv("SANDBOX", "auto").strip().lower()
    if choice not in ("auto", "docker", "process"):
        raise ValueError(f"SANDBOX must be 'auto', 'docker' or 'process', not {choice!r}.")
    if choice == "docker" and not docker_available():
        raise RuntimeError("SANDBOX=docker but Docker is not running. Start Docker Desktop and try again.")
    if choice == "auto":
        if docker_available():
            return "docker"
        print("⚠️ [Sandbox] Docker is not running: generated code will run as a plain process "
              "with full access to this machine. Start Docker Desktop for isolation.")
        return "process"
    return choice


def ensure_image(image: str) -> None:
    """Build the default sandbox image on first use. Custom images must already exist."""
    exists = subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode == 0
    if exists:
        return
    if image != DEFAULT_IMAGE:
        raise RuntimeError(f"Sandbox image {image!r} not found. Build or pull it first.")
    print(f"🐳 [Sandbox] Building the sandbox image {image} (first run only, takes a minute)...")
    build = subprocess.run(
        ["docker", "build", "-t", image, "-f", str(DOCKER_DIR / "sandbox.Dockerfile"), str(DOCKER_DIR)],
        capture_output=True, text=True,
    )
    if build.returncode != 0:
        raise RuntimeError(f"Building the sandbox image failed:\n{build.stderr[-3000:]}")


def timeout_message(timeout: int) -> str:
    return (f"Execution timed out after {timeout} seconds. The evaluation is too slow, usually because "
            "one-hot encoding creates too many columns. In load_data, drop free-text and very "
            "high-cardinality columns (names, addresses, ticket or account numbers).")


def worker_count(backend: str) -> int:
    """Parallel jobs for tree models: the container's CPU limit, or up to 4 local cores."""
    if backend == "docker":
        return max(1, int(float(os.getenv("SANDBOX_CPUS", "2"))))
    return max(1, min(4, os.cpu_count() or 1))


# --- Process backend ---------------------------------------------------------

def execute_script(
    script_path: str,
    args: Sequence[str] = (),
    cwd: Optional[str] = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> Tuple[bool, str, str]:
    """Run a Python script as a plain subprocess with a timeout. Returns (ok, stdout, stderr)."""
    if not Path(script_path).exists():
        return False, "", f"Script not found at path: {script_path}"
    try:
        process = subprocess.run(
            # -B: never write or trust .pyc caches. Python checks a cache against the source's
            # size and modification time to the second, so a same-length fix written within the
            # same second (Churn -> churn) would silently run the old compiled code.
            [sys.executable, "-B", str(script_path), *args],
            capture_output=True, text=True, timeout=timeout, cwd=cwd,
        )
        return process.returncode == 0, process.stdout, process.stderr
    except subprocess.TimeoutExpired:
        return False, "", timeout_message(timeout)
    except Exception as e:  # noqa: BLE001 - report any launch failure to the debugger
        return False, "", str(e)


# --- Docker backend ----------------------------------------------------------

def docker_run_command(run_dir: str, dataset_path: Optional[str], script: str,
                       args: Sequence[str], name: str) -> list[str]:
    """The exact `docker run` command, with every restriction spelled out."""
    cmd = [
        "docker", "run", "--rm", "--name", name,
        "--network", "none",                       # no internet, no local network
        "--read-only",                             # container filesystem is read-only...
        "--tmpfs", "/tmp:rw,size=256m",            # ...except a small scratch space
        "--cap-drop", "ALL",                       # no Linux capabilities
        "--security-opt", "no-new-privileges",
        "--pids-limit", "256",                     # no fork bombs
        "--memory", os.getenv("SANDBOX_MEMORY", "2g"),
        "--cpus", os.getenv("SANDBOX_CPUS", "2"),
        "-v", f"{Path(run_dir).resolve()}:{CONTAINER_WORKDIR}:rw",  # the only writable host folder
        "-w", CONTAINER_WORKDIR,
    ]
    if hasattr(os, "getuid"):
        # Write output files as the current user, so they are not owned by root on Linux.
        cmd += ["--user", f"{os.getuid()}:{os.getgid()}"]
    if dataset_path:
        # Mounted at the same path so pipeline.py's pd.read_csv(...) works unchanged.
        data = str(Path(dataset_path).resolve())
        cmd += ["-v", f"{data}:{data}:ro"]
    # Note: no -e flags. Host environment variables (API keys) are never passed in.
    cmd += [sandbox_image(), "python", "-B", script, *args]  # -B: no stale .pyc (see execute_script)
    return cmd


def execute_in_docker(run_dir: str, dataset_path: Optional[str], script: str,
                      args: Sequence[str] = (), timeout: int = DEFAULT_TIMEOUT) -> Tuple[bool, str, str]:
    """Run `python <script>` from the run folder inside a locked-down container."""
    ensure_image(sandbox_image())
    name = f"mlops-sandbox-{uuid.uuid4().hex[:12]}"
    try:
        process = subprocess.run(
            docker_run_command(run_dir, dataset_path, script, args, name),
            capture_output=True, text=True, timeout=timeout,
        )
        stderr = process.stderr
        if process.returncode == 137:
            stderr += "\nThe container was killed, most likely for using more memory than allowed."
        return process.returncode == 0, process.stdout, stderr
    except subprocess.TimeoutExpired:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        return False, "", timeout_message(timeout)


# --- Generated-code checks and the evaluation run ----------------------------

def check_generated_code(code: str) -> Optional[str]:
    """Cheap static checks before running anything. Returns an error message or None."""
    stripped = (code or "").strip()
    if stripped in ("", "...", "…") or len(stripped.splitlines()) < 4:
        return "ValidationError: Generated code is incomplete or contains only placeholders ('...')."
    try:
        tree = ast.parse(stripped)
    except SyntaxError as e:
        return f"SyntaxError: {e.msg} (line {e.lineno}): {e.text!r}"
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    missing = [name for name in REQUIRED_FUNCTIONS if name not in functions]
    if missing:
        return f"ValidationError: pipeline.py must define these functions at top level: {', '.join(missing)}."
    if len(functions["load_data"].args.args) != 1:
        return ("ValidationError: load_data must take exactly one argument, dataset_path, and read the CSV with "
                "pd.read_csv(dataset_path). The harness passes the path; never hardcode it.")
    return None


def run_pipeline(run_dir: str, problem_type: str, candidates: Sequence[str],
                 dataset_path: Optional[str] = None, timeout: int = DEFAULT_TIMEOUT,
                 backend: Optional[str] = None, preprocessing: Optional[dict] = None
                 ) -> Tuple[bool, str, str, Optional[dict]]:
    """Check pipeline.py, run the evaluation harness on it and verify the outputs.

    ``candidates`` are the model names from the strategy; the harness compares them.
    ``preprocessing`` holds the strategy's numeric_imputation, numeric_scaling and
    categorical_encoding; the harness builds the preprocessor from them.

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
    if not dataset_path:
        raise ValueError("run_pipeline needs dataset_path: the harness passes it to load_data().")
    config = {"candidates": list(candidates), "dataset_path": str(Path(dataset_path).resolve()),
              "preprocessing": dict(preprocessing or {})}
    (run / "candidates.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    shutil.rmtree(run / "__pycache__", ignore_errors=True)  # in case an older run left a cache behind
    for name in ("metrics.json", "model.joblib"):
        (run / name).unlink(missing_ok=True)

    backend = backend or sandbox_backend()
    args = ["--problem-type", problem_type, "--n-jobs", str(worker_count(backend))]
    if backend == "docker":
        ok, stdout, stderr = execute_in_docker(str(run), dataset_path, "evaluate.py", args, timeout)
    else:
        ok, stdout, stderr = execute_script(str(run / "evaluate.py"), args=args, cwd=str(run), timeout=timeout)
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
