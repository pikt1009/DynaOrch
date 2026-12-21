from wmsched_llm.safety.guard import DockerSandbox


class FakeContainer:
    def wait(self, timeout):
        return {"StatusCode": 0}

    def logs(self):
        return b'{"index": 0, "passed": true}\n'

    def remove(self, force=True):
        return None


class FakeContainers:
    def __init__(self):
        self.kwargs = None

    def run(self, **kwargs):
        self.kwargs = kwargs
        return FakeContainer()


class FakeDocker:
    def __init__(self):
        self.containers = FakeContainers()


class UnreachableDocker:
    def ping(self):
        raise ConnectionError("daemon unavailable")


def test_sandbox_disables_network_and_limits_container():
    client = FakeDocker()
    sandbox = DockerSandbox(client=client, timeout_sec=2)
    result = sandbox.execute_code("def f(): return 1", ["assert f() == 1"])
    options = client.containers.kwargs
    assert result["test_results"] == [True]
    assert options["network_mode"] == "none"
    assert options["read_only"] is True
    assert options["pids_limit"] == 64
    assert options["mem_limit"] == "256m"
    assert "/tmp" in options["tmpfs"]


def test_sandbox_reports_unreachable_daemon(monkeypatch):
    import sys
    import types

    docker_module = types.SimpleNamespace(from_env=lambda: UnreachableDocker())
    monkeypatch.setitem(sys.modules, "docker", docker_module)
    sandbox = DockerSandbox(timeout_sec=2)
    assert sandbox.available is False
