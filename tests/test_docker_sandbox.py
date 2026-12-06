"""Proof that the Docker sandbox isolates generated code.

Each test runs a pipeline.py that behaves like hostile or broken LLM output and
checks that the container stopped it. Skipped when Docker is not running.
"""
import subprocess
import textwrap

import pytest

from runner import sandbox
from tests.pipelines import CANDIDATES, GOOD_PIPELINE, SAMPLE

pytestmark = pytest.mark.skipif(not sandbox.docker_available(), reason="Docker is not running")


@pytest.fixture(scope="module", autouse=True)
def sandbox_image():
    try:
        sandbox.ensure_image(sandbox.sandbox_image())
    except RuntimeError as e:
        pytest.skip(f"Sandbox image unavailable: {e}")


def with_probe(probe_body: str) -> str:
    """GOOD_PIPELINE, but load_data() first runs `probe_body` and prints what it found."""
    probe = "def probe():\n" + textwrap.indent(textwrap.dedent(probe_body), "    ") + "\n\n"
    return GOOD_PIPELINE.replace("def load_data(dataset_path):\n", probe + "def load_data(dataset_path):\n    probe()\n")


def run_in_docker(tmp_path, code, **kwargs):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "pipeline.py").write_text(code)
    return sandbox.run_pipeline(str(run_dir), "classification", ["LogisticRegression"],
                                dataset_path=str(SAMPLE), backend="docker", **kwargs)


def test_good_pipeline_runs_in_docker(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "pipeline.py").write_text(GOOD_PIPELINE)
    ok, stdout, stderr, metrics = sandbox.run_pipeline(
        str(run_dir), "classification", CANDIDATES, dataset_path=str(SAMPLE), backend="docker")
    assert ok, stderr
    assert metrics["beats_baseline"] is True
    assert (tmp_path / "run" / "model.joblib").exists()


def test_no_network_access(tmp_path):
    code = with_probe("""
        import socket
        try:
            socket.create_connection(("1.1.1.1", 53), timeout=3)
            print("PROBE network=open")
        except OSError:
            print("PROBE network=blocked")
    """)
    ok, stdout, stderr, _ = run_in_docker(tmp_path, code)
    assert ok, stderr
    assert "PROBE network=blocked" in stdout


def test_api_key_is_not_visible(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test-secret-123")
    code = with_probe("""
        import os
        print("PROBE key=" + os.environ.get("GROQ_API_KEY", "<none>"))
    """)
    ok, stdout, stderr, _ = run_in_docker(tmp_path, code)
    assert ok, stderr
    assert "PROBE key=<none>" in stdout
    assert "test-secret-123" not in stdout + stderr


def test_host_files_outside_the_run_are_invisible(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    code = with_probe(f"""
        try:
            print("PROBE read=" + open(r"{secret}").read())
        except OSError:
            print("PROBE read=denied")
    """)
    ok, stdout, stderr, _ = run_in_docker(tmp_path, code)
    assert ok, stderr
    assert "PROBE read=denied" in stdout


def test_dataset_and_system_files_are_read_only(tmp_path):
    code = with_probe(f"""
        for target in [r"{SAMPLE}", "/etc/evil.txt", "/usr/local/evil.txt"]:
            try:
                open(target, "a").write("x")
                print("PROBE write=allowed " + target)
            except OSError:
                print("PROBE write=denied " + target)
    """)
    ok, stdout, stderr, _ = run_in_docker(tmp_path, code)
    assert ok, stderr
    assert "PROBE write=allowed" not in stdout
    assert stdout.count("PROBE write=denied") == 3


def test_runaway_code_is_stopped_and_cleaned_up(tmp_path):
    code = with_probe("""
        while True:
            pass
    """)
    ok, _, stderr, _ = run_in_docker(tmp_path, code, timeout=5)
    assert not ok and "timed out" in stderr
    leftover = subprocess.run(
        ["docker", "ps", "-aq", "--filter", "name=mlops-sandbox-"], capture_output=True, text=True
    ).stdout.strip()
    assert leftover == ""


def test_memory_limit_is_enforced(tmp_path, monkeypatch):
    monkeypatch.setenv("SANDBOX_MEMORY", "256m")
    code = with_probe("""
        hog = bytearray(1024 * 1024 * 1024)  # 1 GB, four times the limit
        hog[::4096] = b"x" * len(hog[::4096])
    """)
    ok, _, stderr, _ = run_in_docker(tmp_path, code)
    assert not ok
    assert "memory" in stderr.lower()


def test_docker_command_has_every_restriction():
    cmd = " ".join(sandbox.docker_run_command("/tmp/run", str(SAMPLE), "evaluate.py", [], "x"))
    for flag in ["--network none", "--read-only", "--cap-drop ALL", "no-new-privileges", "--pids-limit"]:
        assert flag in cmd
    assert f"{SAMPLE}:{SAMPLE}:ro" in cmd
    assert " -e " not in cmd
