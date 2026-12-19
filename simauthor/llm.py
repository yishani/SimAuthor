"""One small interface to language models: Gemini, any OpenAI-compatible
endpoint (DeepSeek, OpenAI, vLLM, ...), and an offline mock.

Temporary errors are retried; anything else raises ProviderError and stops the run.
"""

import base64
import os
import random
import re
import time
from typing import Optional

DEFAULT_MODEL = "gemini-3.1-pro-preview"

_RETRYABLE = {408, 409, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS, _FIRST_DELAY, _MAX_DELAY = 8, 5.0, 180.0
_TIMEOUT_S = 600


class ProviderError(RuntimeError):
    """The model provider failed in a way that retrying will not fix (or retries ran out)."""


class MissingAPIKeyError(ValueError):
    """No API key for the chosen model; the message says how to set one."""


def _status(e: Exception) -> Optional[int]:
    for attr in ("status_code", "code", "status"):
        v = getattr(e, attr, None)
        if isinstance(v, int):
            return v
    m = re.search(r"\b(4\d\d|5\d\d)\b", str(e))   # some SDKs only put it in the message
    return int(m.group(1)) if m else None


def _retryable(e: Exception) -> bool:
    status = _status(e)
    if status is not None:
        return status in _RETRYABLE
    msg = str(e).lower()
    return isinstance(e, (ConnectionError, TimeoutError)) or "timeout" in msg or "timed out" in msg or "connection" in msg


def _key(*names: str) -> Optional[str]:
    for name in names:
        if os.environ.get(name):
            return os.environ[name]
    for name in names:   # fallback: ./.env
        try:
            for line in open(os.path.join(os.getcwd(), ".env")):
                k, sep, v = line.strip().partition("=")
                v = v.split(" #")[0].split("\t#")[0].strip().strip("'\"")   # a trailing comment is not part of the key
                if sep and k.strip().removeprefix("export ").strip() == name and v and not v.startswith("#"):
                    return v
        except OSError:
            break
    return None


def _key_help(model: str, names) -> str:
    return (f"No API key for {model}.\n"
            f"  Set {' or '.join(names)} in your environment (or in a .env file here), or pick another model:\n"
            f"    --model gemini-3.1-pro-preview   GEMINI_API_KEY (the paper's default)\n"
            f"    --model deepseek-v4-pro          DEEPSEEK_API_KEY\n"
            f"    --model <name>                   any OpenAI-compatible endpoint: OPENAI_API_KEY (+ OPENAI_BASE_URL)\n"
            f"    --model mock                     offline dry run, no key")


class Client:
    """Retries, usage accounting; a backend implements ``_request``."""

    model_name = ""
    supports_images = True
    max_output_tokens = 65536     # requests ask for at most this many output tokens

    def __init__(self):
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "seconds": 0.0}
        self._last_usage = (0, 0)

    def generate(self, prompt: str, *, temperature: float = 0.3, max_tokens: int = 8192,
                 images: Optional[list] = None, code_execution: bool = False,
                 web_search: bool = False) -> str:
        images = images if (images and self.supports_images) else None
        max_tokens = min(max_tokens, self.max_output_tokens)
        for attempt in range(_MAX_ATTEMPTS):
            t0 = time.time()
            self._last_usage = (0, 0)
            try:
                text = self._request(prompt, temperature=temperature, max_tokens=max_tokens,
                                     images=images, code_execution=code_execution, web_search=web_search)
            except Exception as e:
                if not _retryable(e):
                    raise ProviderError(f"{self.model_name}: {e}") from e
                if attempt == _MAX_ATTEMPTS - 1:
                    raise ProviderError(f"{self.model_name}: still failing after {_MAX_ATTEMPTS} tries: {e}") from e
                wait = min(_FIRST_DELAY * 2 ** attempt, _MAX_DELAY) * random.uniform(0.75, 1.25)
                print(f"  [LLM] temporary error ({e}); retrying in {wait:.0f} s")
                time.sleep(wait)
                continue
            self.usage["calls"] += 1
            self.usage["input_tokens"] += int(self._last_usage[0] or 0)
            self.usage["output_tokens"] += int(self._last_usage[1] or 0)
            self.usage["seconds"] += time.time() - t0
            return (text or "").strip()

    def _request(self, prompt, **kw) -> str:
        raise NotImplementedError


class GeminiClient(Client):
    def __init__(self, model_name: str = DEFAULT_MODEL):
        super().__init__()
        self.model_name = model_name
        key = _key("GEMINI_API_KEY", "GOOGLE_API_KEY")
        if not key:
            raise MissingAPIKeyError(_key_help(model_name, ("GEMINI_API_KEY",)))
        from google import genai
        from google.genai import types
        self.types = types
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1), timeout=_TIMEOUT_S * 1000))

    def _request(self, prompt, *, temperature, max_tokens, images, code_execution, web_search):
        t = self.types
        tools = ([t.Tool(code_execution=t.ToolCodeExecution())] if code_execution else []) + \
                ([t.Tool(google_search=t.GoogleSearch())] if web_search else [])
        contents = prompt
        if images:
            contents = [t.Part.from_text(text=prompt)] + [
                t.Part.from_bytes(data=open(p, "rb").read(), mime_type="image/png") for p in images]
        resp = self.client.models.generate_content(
            model=self.model_name, contents=contents,
            config=t.GenerateContentConfig(tools=tools or None, temperature=temperature,
                                           max_output_tokens=max_tokens))
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            self._last_usage = (um.prompt_token_count or 0,
                                (um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0))
        try:
            return resp.text or ""
        except Exception:
            parts = resp.candidates[0].content.parts if resp.candidates else []
            return "\n".join(p.text for p in parts if getattr(p, "text", None))


class OpenAICompatibleClient(Client):
    """Any chat-completions endpoint. Gemini-only tools (search, code execution) are ignored.
    SIMAUTHOR_NO_IMAGES=1: a text-only model (DeepSeek is treated as text-only).
    SIMAUTHOR_MAX_TOKENS: the model's output-token limit (default 32768)."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model_name = model_name
        deepseek = model_name.startswith("deepseek")
        names = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY") if deepseek else ("OPENAI_API_KEY",)
        key = _key(*names)
        if not key:
            raise MissingAPIKeyError(_key_help(model_name, names))
        self.supports_images = not (deepseek or os.environ.get("SIMAUTHOR_NO_IMAGES"))
        self.max_output_tokens = int(os.environ.get("SIMAUTHOR_MAX_TOKENS", 32768))
        from openai import OpenAI
        self.client = OpenAI(api_key=key, timeout=_TIMEOUT_S, max_retries=0,
                             base_url=_key("OPENAI_BASE_URL") or ("https://api.deepseek.com" if deepseek else None))

    def _request(self, prompt, *, temperature, max_tokens, images, **_):
        content = prompt
        if images:
            content = [{"type": "text", "text": prompt}] + [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,"
                                                    + base64.b64encode(open(p, "rb").read()).decode()}}
                for p in images]
        resp = self.client.chat.completions.create(
            model=self.model_name, messages=[{"role": "user", "content": content}],
            temperature=temperature, max_tokens=max_tokens)
        u = getattr(resp, "usage", None)
        if u is not None:
            self._last_usage = (u.prompt_tokens or 0, u.completion_tokens or 0)
        return resp.choices[0].message.content or ""


class MockClient(Client):
    """Offline: a fixed blueprint, a small valid simulator, a mechanism JSON."""

    model_name = "mock"

    def _request(self, prompt, **_) -> str:
        from . import _mock
        return _mock.respond(prompt, self.usage["calls"] + 1)


def create_client(model_name: str = DEFAULT_MODEL) -> Client:
    if model_name == "mock":
        return MockClient()
    if model_name.startswith("gemini"):
        return GeminiClient(model_name)
    return OpenAICompatibleClient(model_name)
