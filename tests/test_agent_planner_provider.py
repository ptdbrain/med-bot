from app.agent.planner_providers import OllamaPlanProvider


def test_ollama_plan_provider_sends_json_schema_and_returns_content(monkeypatch):
    seen = {}

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": '{"goal":"x"}'}

    def post(url, **kwargs):
        seen.update(url=url, kwargs=kwargs)
        return Response()

    monkeypatch.setattr("app.agent.planner_providers.requests.post", post)
    result = OllamaPlanProvider("http://localhost:11434", "model").generate_plan("x", {"type": "object"})
    assert result == '{"goal":"x"}' and seen["kwargs"]["json"]["format"] == {"type": "object"}
