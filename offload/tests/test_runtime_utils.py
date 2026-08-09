from offload.benchmarks.dag_policy import runtime_utils


def test_shutdown_llm_falls_back_to_nested_core_client(monkeypatch):
    calls = []

    class CoreClient:
        def shutdown(self):
            calls.append("core")

    class Engine:
        engine_core = CoreClient()

    class LLM:
        llm_engine = Engine()

    monkeypatch.setattr(runtime_utils.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(runtime_utils.time, "sleep", lambda _: calls.append("sleep"))

    runtime_utils.shutdown_llm(LLM())

    assert calls == ["core", "gc", "sleep"]


def test_shutdown_llm_prefers_public_shutdown(monkeypatch):
    calls = []

    class CoreClient:
        def shutdown(self):
            calls.append("core")

    class Engine:
        engine_core = CoreClient()

    class LLM:
        llm_engine = Engine()

        def shutdown(self):
            calls.append("llm")

    monkeypatch.setattr(runtime_utils.gc, "collect", lambda: calls.append("gc"))
    monkeypatch.setattr(runtime_utils.time, "sleep", lambda _: calls.append("sleep"))

    runtime_utils.shutdown_llm(LLM())

    assert calls == ["llm", "gc", "sleep"]
