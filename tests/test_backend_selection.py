import pytest

from runner import sandbox


@pytest.fixture
def docker_is(monkeypatch):
    def set_state(running: bool):
        monkeypatch.setattr(sandbox, "docker_available", lambda: running)
    return set_state


def test_auto_prefers_docker(monkeypatch, docker_is):
    docker_is(True)
    monkeypatch.setenv("SANDBOX", "auto")
    assert sandbox.sandbox_backend() == "docker"


def test_auto_falls_back_to_process_with_a_warning(monkeypatch, docker_is, capsys):
    docker_is(False)
    monkeypatch.delenv("SANDBOX", raising=False)
    assert sandbox.sandbox_backend() == "process"
    assert "Docker is not running" in capsys.readouterr().out


def test_requiring_docker_fails_clearly_when_it_is_off(monkeypatch, docker_is):
    docker_is(False)
    monkeypatch.setenv("SANDBOX", "docker")
    with pytest.raises(RuntimeError, match="Start Docker Desktop"):
        sandbox.sandbox_backend()


def test_process_can_be_chosen_explicitly(monkeypatch, docker_is):
    docker_is(True)
    monkeypatch.setenv("SANDBOX", "process")
    assert sandbox.sandbox_backend() == "process"


def test_unknown_backend_is_rejected(monkeypatch):
    monkeypatch.setenv("SANDBOX", "vm")
    with pytest.raises(ValueError):
        sandbox.sandbox_backend()
