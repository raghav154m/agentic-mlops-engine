import os

# The harness and workflow tests run generated code as a plain process so they are
# fast and need no Docker. tests/test_docker_sandbox.py tests the container explicitly.
os.environ.setdefault("SANDBOX", "process")
