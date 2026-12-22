"""OpenAI-compatible client for the Kilo AI Gateway (free and keyed models)."""
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urljoin
from urllib.request import Request, urlopen

DEFAULT_BASE_URL = "https://ai-gateway.kilo.ai/api/v1"
DEFAULT_MODEL = "kilo-auto/free"
HEALTH_CACHE_SECONDS = 30

_STATUS_HINTS = {
    401: "Kilo API key was rejected. Check KILO_API_KEY or use a free model.",
    402: "Kilo account has no credits. Add credits or use a free model such as kilo-auto/free.",
    403: "Kilo Gateway denied access to this model.",
    404: "The requested Kilo model is not available.",
    429: "Kilo free-model rate limit reached. Wait briefly before retrying.",
    503: "Kilo Gateway is temporarily unavailable.",
}


class KiloGatewayError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def _error_message(error):
    body = getattr(error, "read", None)
    raw = ""
    if callable(body):
        try:
            raw = body(4000).decode("utf-8", "replace")
        except (OSError, ValueError, AttributeError):
            raw = ""
    detail = ""
    if raw:
        try:
            data = json.loads(raw)
            err = data.get("error", data)
            if isinstance(err, dict):
                detail = str(err.get("message") or err.get("title") or "")
            elif isinstance(err, str):
                detail = err
        except ValueError:
            detail = raw[:200]
    status = getattr(error, "code", None)
    hint = _STATUS_HINTS.get(status)
    if hint:
        return KiloGatewayError(hint + (" (" + detail[:180] + ")" if detail else ""), status)
    return KiloGatewayError(detail[:240] or str(error)[:240], status)


class KiloGateway:
    def __init__(self):
        self.base_url = os.environ.get("KILO_GATEWAY_URL", DEFAULT_BASE_URL).strip().rstrip("/") + "/"
        self.model = os.environ.get("KILO_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
        self.api_key = os.environ.get("KILO_API_KEY", "").strip()
        try:
            self.timeout = max(5, min(120, int(os.environ.get("KILO_GATEWAY_TIMEOUT", "45"))))
        except ValueError:
            self.timeout = 45
        parsed = urlparse(self.base_url)
        self.configured = parsed.scheme == "https" and bool(parsed.netloc) and bool(self.model)
        self._health_cache = None
        self._health_time = 0.0
        self._free_models_cache = None

    def _headers(self):
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        return headers

    def _request(self, path, body=None):
        url = urljoin(self.base_url, path.lstrip("/"))
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = Request(url, data=data, headers=self._headers(), method="POST" if data else "GET")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                payload = response.read(2_000_000).decode("utf-8", "replace")
            return json.loads(payload)
        except HTTPError as error:
            raise _error_message(error) from error
        except (URLError, TimeoutError, ValueError, OSError) as error:
            raise KiloGatewayError("Kilo AI Gateway unavailable: " + str(error)[:180]) from error

    def free_models(self):
        if self._free_models_cache is not None:
            return self._free_models_cache
        data = self._request("models")
        items = data.get("data", data) if isinstance(data, dict) else data
        models = []
        if isinstance(items, list):
            for item in items:
                model_id = item.get("id") if isinstance(item, dict) else item
                if isinstance(model_id, str) and (":free" in model_id or model_id == "kilo-auto/free"):
                    if model_id not in models:
                        models.append(model_id)
        self._free_models_cache = models
        return models

    def health(self):
        if not self.configured:
            return {"configured": False, "ready": False, "engine": "kilo-ai-gateway"}
        now = time.time()
        if self._health_cache is not None and now - self._health_time < HEALTH_CACHE_SECONDS:
            return self._health_cache
        try:
            data = self._request("models")
            items = data.get("data", data) if isinstance(data, dict) else data
            available = []
            if isinstance(items, list):
                available = {item.get("id") for item in items if isinstance(item, dict)}
            ready = bool(available) and (self.model in available or self.model == "kilo-auto/free"
                                         or any(":free" in item for item in available))
            result = {"configured": True, "ready": ready, "engine": "kilo-ai-gateway",
                      "model": self.model, "authenticated": bool(self.api_key)}
        except KiloGatewayError as error:
            result = {"configured": True, "ready": False, "engine": "kilo-ai-gateway",
                      "model": self.model, "error": str(error)[:200]}
        self._health_cache = result
        self._health_time = now
        return result

    @staticmethod
    def _content_text(message):
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [str(part.get("text", "")) for part in content if isinstance(part, dict)]
            if " ".join(parts).strip():
                return " ".join(parts).strip()
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        return reasoning.strip() if isinstance(reasoning, str) else ""

    def _candidates(self):
        candidates = [self.model]
        if self.model == DEFAULT_MODEL or self.model.endswith(":free"):
            try:
                for item in self.free_models():
                    if item not in candidates:
                        candidates.append(item)
                    if len(candidates) >= 3:
                        break
            except KiloGatewayError:
                pass
        return candidates

    def chat(self, messages, max_tokens=1400, temperature=0.6):
        if not self.configured:
            return {"ok": False, "error": "The Kilo AI Gateway is not configured."}
        clean = []
        for item in messages or []:
            if not isinstance(item, dict) or item.get("role") not in {"system", "user", "assistant"}:
                continue
            content = self._content_text(item)
            if content:
                clean.append({"role": item["role"], "content": content[:12000]})
        if not clean:
            return {"ok": False, "error": "No valid messages were supplied to the Kilo AI Gateway."}
        budget = max(128, min(8192, int(max_tokens)))
        body = {"messages": clean[-14:], "max_tokens": budget, "temperature": temperature}
        errors = []
        for model in self._candidates():
            body["model"] = model
            try:
                data = self._request("chat/completions", body)
                choices = data.get("choices") if isinstance(data, dict) else None
                if not isinstance(choices, list) or not choices:
                    errors.append("Kilo AI Gateway returned no choices.")
                    continue
                reply = self._content_text(choices[0].get("message", {}))
                if not reply:
                    errors.append("Kilo AI Gateway returned an empty response.")
                    continue
                return {"ok": True, "reply": reply, "engine": "kilo-ai-gateway",
                        "model": data.get("model", model) if isinstance(data, dict) else model}
            except KiloGatewayError as error:
                errors.append(str(error))
                if getattr(error, "status", None) not in (400, 404):
                    break
        return {"ok": False, "error": " | ".join(dict.fromkeys(errors))[:400] or "Kilo AI Gateway request failed."}
