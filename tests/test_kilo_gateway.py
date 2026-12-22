import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from backend.cognition.kilo_gateway import KiloGateway, KiloGatewayError
from backend.cognition.neural_runtime import NeuralRuntime


class _FakeResponse:
    def __init__(self, payload):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self, _limit=None):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class KiloGatewayTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(
            "os.environ",
            {"KILO_GATEWAY_URL": "https://ai-gateway.kilo.ai/api/v1",
             "KILO_MODEL": "kilo-auto/free", "KILO_API_KEY": ""},
            clear=False,
        )
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_chat_returns_reply_and_model(self):
        payload = {"model": "kilo-auto/free", "choices": [{"message": {"content": "Hello from Kilo"}}]}
        with patch("backend.cognition.kilo_gateway.urlopen", return_value=_FakeResponse(payload)) as mocked:
            result = KiloGateway().chat([{"role": "user", "content": "hi"}])
        self.assertTrue(result["ok"])
        self.assertEqual(result["reply"], "Hello from Kilo")
        self.assertEqual(result["engine"], "kilo-ai-gateway")
        request = mocked.call_args.args[0]
        self.assertEqual(request.full_url, "https://ai-gateway.kilo.ai/api/v1/chat/completions")
        body = json.loads(request.data.decode())
        self.assertEqual(body["model"], "kilo-auto/free")
        self.assertNotIn("Authorization", request.headers)

    def test_chat_sends_api_key_when_configured(self):
        with patch.dict("os.environ", {"KILO_API_KEY": "test-key-not-secret"}):
            gateway = KiloGateway()
        payload = {"model": "m/free", "choices": [{"message": {"content": "ok"}}]}
        with patch("backend.cognition.kilo_gateway.urlopen", return_value=_FakeResponse(payload)) as mocked:
            gateway.chat([{"role": "user", "content": "hi"}])
        self.assertEqual(mocked.call_args.args[0].get_header("Authorization"), "Bearer test-key-not-secret")

    def test_chat_falls_back_to_discovered_free_model(self):
        models = {"data": [{"id": "kilo-auto/free"}, {"id": "fallback-model:free"}]}
        failure = HTTPError("https://ai-gateway.kilo.ai/api/v1/chat/completions", 404, "Not Found", {}, io.BytesIO(b'{"error":{"message":"Unknown model"}}'))
        success = {"model": "fallback-model:free", "choices": [{"message": {"content": "Fallback reply"}}]}
        calls = []

        def fake_urlopen(request, timeout=None):
            calls.append(request.full_url)
            if request.full_url.endswith("/models"):
                return _FakeResponse(models)
            if len(calls) == 2:
                raise failure
            return _FakeResponse(success)

        with patch("backend.cognition.kilo_gateway.urlopen", side_effect=fake_urlopen):
            result = KiloGateway().chat([{"role": "user", "content": "hi"}])
        self.assertTrue(result["ok"])
        self.assertEqual(result["reply"], "Fallback reply")
        self.assertTrue(any(url.endswith("/models") for url in calls))

    def test_rate_limit_has_actionable_error(self):
        error = HTTPError("https://ai-gateway.kilo.ai/api/v1/chat/completions", 429, "Too Many Requests", {}, io.BytesIO(b'{"error":{"message":"slow down"}}'))
        with patch("backend.cognition.kilo_gateway.urlopen", side_effect=error):
            result = KiloGateway().chat([{"role": "user", "content": "hi"}])
        self.assertFalse(result["ok"])
        self.assertIn("rate limit", result["error"])

    def test_health_reports_ready_from_free_models(self):
        payload = {"data": [{"id": "kilo-auto/free"}]}
        with patch("backend.cognition.kilo_gateway.urlopen", return_value=_FakeResponse(payload)):
            status = KiloGateway().health()
        self.assertTrue(status["ready"])
        self.assertEqual(status["engine"], "kilo-ai-gateway")

    def test_neural_runtime_prefers_gateway_then_private_fallback(self):
        private = HTTPError("https://private.invalid/generate", 500, "Error", {}, io.BytesIO(b"{}"))
        gateway = {"ok": True, "reply": "Gateway answer", "engine": "kilo-ai-gateway", "model": "kilo-auto/free"}
        with patch.dict("os.environ", {"EXPERT802_NEURAL_URL": "https://private.invalid/generate"}):
            runtime = NeuralRuntime()
        with patch.object(runtime.kilo, "chat", return_value=gateway):
            result = runtime.generate("hi")
        self.assertEqual(result["reply"], "Gateway answer")
        self.assertTrue(result["online_model_used"])


if __name__ == "__main__":
    unittest.main()
