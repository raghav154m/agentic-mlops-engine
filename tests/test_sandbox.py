import textwrap

from runner.sandbox import execute_script

VALID_SCRIPT = textwrap.dedent("""\
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3]})
    total = int(df["a"].sum())

    # padding lines so the script passes the minimum-length guard
    result = total * 2
    print(f"total={total} result={result}")
    """)


def write(tmp_path, name, code):
    path = tmp_path / name
    path.write_text(code)
    return str(path)


def test_valid_script_succeeds(tmp_path):
    ok, stdout, stderr = execute_script(write(tmp_path, "ok.py", VALID_SCRIPT))
    assert ok
    assert "total=6 result=12" in stdout


def test_runtime_error_is_captured(tmp_path):
    code = VALID_SCRIPT + 'print(df["missing_column"])\n'
    ok, _, stderr = execute_script(write(tmp_path, "bad.py", code))
    assert not ok
    assert "KeyError" in stderr
    assert "missing_column" in stderr


def test_timeout_is_reported(tmp_path):
    code = VALID_SCRIPT + "import time\ntime.sleep(5)\n"
    ok, _, stderr = execute_script(write(tmp_path, "slow.py", code), timeout=1)
    assert not ok
    assert "timed out" in stderr


def test_missing_script(tmp_path):
    ok, _, stderr = execute_script(str(tmp_path / "nope.py"))
    assert not ok
    assert "not found" in stderr


def test_placeholder_script_is_rejected(tmp_path):
    ok, _, stderr = execute_script(write(tmp_path, "lazy.py", "...\n"))
    assert not ok
    assert "incomplete" in stderr
