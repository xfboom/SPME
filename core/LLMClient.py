# core/LLMClient.py
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request

try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
except ModuleNotFoundError:
    ChatOpenAI = None
    HumanMessage = None

from config.settings import get_llm_api_config, get_llm_role_config


class LLMClient:
    """
    LLM client wrapper.

    Supports:
    - LangChain ChatOpenAI when langchain-openai is installed.
    - OpenAI-compatible local servers via stdlib HTTP, e.g. vLLM, LM Studio,
      llama.cpp server, or Ollama's OpenAI-compatible endpoint.
    - Native Ollama /api/chat.
    """

    def __init__(
        self,
        model_name: str | None = None,
        temperature: float | None = None,
        provider: str | None = None,
        role: str = "target",
        max_output_tokens: int | None = None,
        timeout: int = 600,
    ):
        self.config = get_llm_api_config(provider, role=role, model_override=model_name)
        self.role = role
        role_config = get_llm_role_config(role)
        self.provider = self.config.provider
        self.temperature = temperature if temperature is not None else role_config.temperature if role_config.temperature is not None else 0.7
        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else role_config.max_output_tokens
            if role_config.max_output_tokens is not None
            else 256
        )
        self.timeout = timeout
        self.model_name = self.config.model
        self.base_url = (self.config.base_url or "").rstrip("/")
        self.api_key = self.config.api_key
        self.model = None
        self.prefer_curl = self.provider == "volc" or os.environ.get("LLM_HTTP_CLIENT", "").lower() == "curl"
        self.max_retries = int(os.environ.get("LLM_MAX_RETRIES", "8"))
        self.retry_base_seconds = float(os.environ.get("LLM_RETRY_BASE_SECONDS", "3"))

        should_use_direct_http = self.provider in {
            "local",
            "openai_compatible",
            "vllm",
            "lmstudio",
            "ollama",
            "volc",
        }

        if not should_use_direct_http and ChatOpenAI is not None and HumanMessage is not None:
            if not self.api_key:
                raise ValueError("Missing API key. Set VOLC_API_KEY or OPENAI_API_KEY.")
            self.model = ChatOpenAI(
                model=self.model_name,
                temperature=self.temperature,
                api_key=self.api_key,
                base_url=self.base_url,
            )

    def invoke(self, message: str) -> str:
        """
        Send a plain text message to the LLM and return its response.
        """
        if self.model is not None:
            response = self.model.invoke([HumanMessage(content=message)])
            return response.content

        if self.provider == "ollama":
            return self._invoke_ollama(message)

        return self._invoke_openai_compatible(message)

    async def ainvoke(self, message: str) -> str:
        """
        Async wrapper used by the evaluator.
        """
        if self.model is not None:
            response = await self.model.ainvoke([HumanMessage(content=message)])
            return response.content
        return await asyncio.to_thread(self.invoke, message)

    def _invoke_openai_compatible(self, message: str) -> str:
        url = self._chat_completions_url()
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": message}],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post_json(url, headers, payload, timeout=self.timeout, prefer_curl=self.prefer_curl)
            except RuntimeError as exc:
                if attempt < self.max_retries and self._is_retryable_error(exc):
                    self._sleep_before_retry(attempt, reason=str(exc))
                    continue
                raise
            if self._is_rate_limit_payload(data) and attempt < self.max_retries:
                self._sleep_before_retry(attempt, data)
                continue
            choices = data.get("choices", [])
            if choices:
                first = choices[0]
                if "message" in first:
                    return first["message"].get("content", "")
                return first.get("text", "")
            if self._is_rate_limit_payload(data):
                raise RuntimeError(f"LLM rate limit after retries: {data}")
            raise RuntimeError(f"LLM response has no choices: {data}")
        raise RuntimeError("LLM request retry loop exited unexpectedly.")

    def _invoke_ollama(self, message: str) -> str:
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": message}],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_output_tokens,
            },
        }
        for attempt in range(self.max_retries + 1):
            try:
                data = self._post_json(
                    url,
                    {"Content-Type": "application/json"},
                    payload,
                    timeout=self.timeout,
                    prefer_curl=self.prefer_curl,
                )
            except RuntimeError as exc:
                if attempt < self.max_retries and self._is_retryable_error(exc):
                    self._sleep_before_retry(attempt, reason=str(exc))
                    continue
                raise
            break
        else:
            raise RuntimeError("LLM request retry loop exited unexpectedly.")
        if "message" in data:
            return data["message"].get("content", "")
        return data.get("response", "")

    def _chat_completions_url(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        if self.base_url.endswith(("/v1", "/v3")):
            return f"{self.base_url}/chat/completions"
        return f"{self.base_url}/v1/chat/completions"

    def _sleep_before_retry(self, attempt: int, data: dict | None = None, reason: str | None = None) -> None:
        error = (data or {}).get("error", {}) if isinstance(data, dict) else {}
        retry_after = error.get("retry_after") or error.get("retryAfter")
        if retry_after is not None:
            try:
                delay = max(1.0, float(retry_after))
            except (TypeError, ValueError):
                delay = self.retry_base_seconds * (attempt + 1)
        else:
            delay = min(self.retry_base_seconds * (2 ** attempt), 90.0)
        label = "rate limited" if data is not None else "request failed"
        suffix = f": {reason[:200]}" if reason else ""
        print(f"[LLMClient] {label}; retrying in {delay:.1f}s{suffix}", flush=True)
        time.sleep(delay)

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        text = str(exc).lower()
        return any(
            marker in text
            for marker in [
                "connection was reset",
                "recv failure",
                "could not reach llm server",
                "curl fallback failed",
                "timed out",
                "timeout",
                "temporarily unavailable",
                "connection aborted",
                "connection refused",
                "connection reset",
                "remote end closed connection",
                "non-json response",
                "502",
                "503",
                "504",
            ]
        )

    @staticmethod
    def _is_rate_limit_payload(data: dict) -> bool:
        if not isinstance(data, dict):
            return False
        error = data.get("error")
        if not isinstance(error, dict):
            return False
        text = " ".join(str(error.get(key, "")) for key in ["code", "message", "type"]).lower()
        return any(
            marker in text
            for marker in [
                "ratelimit",
                "rate limit",
                "toomanyrequests",
                "too many requests",
                "requests are too frequent",
            ]
        )

    @staticmethod
    def _post_json(
        url: str,
        headers: dict,
        payload: dict,
        *,
        timeout: int = 600,
        prefer_curl: bool = False,
    ) -> dict:
        if prefer_curl:
            return LLMClient._post_json_with_curl(url, headers, payload, RuntimeError("curl requested"))

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP error {exc.code} from {url}: {body}") from exc
        except urllib.error.URLError as exc:
            return LLMClient._post_json_with_curl(url, headers, payload, exc)
        return json.loads(body)

    @staticmethod
    def _post_json_with_curl(url: str, headers: dict, payload: dict, original_error: Exception) -> dict:
        curl = shutil.which("curl.exe") or shutil.which("curl")
        if not curl:
            raise RuntimeError(f"Could not reach LLM server at {url}: {original_error}") from original_error

        fd, body_path = tempfile.mkstemp(prefix="llm_payload_", suffix=".json")
        os.close(fd)
        try:
            with open(body_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)

            command = [curl, "-sS", "-X", "POST", url]
            for key, value in headers.items():
                command.extend(["-H", f"{key}: {value}"])
            command.extend(["--data-binary", f"@{body_path}"])

            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Could not reach LLM server at {url}: {original_error}; "
                    f"curl fallback failed: {completed.stderr.strip()}"
                ) from original_error
            try:
                return json.loads(completed.stdout)
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"LLM curl fallback returned non-JSON response from {url}: "
                    f"{completed.stdout[:500]}"
                ) from exc
        finally:
            try:
                os.remove(body_path)
            except OSError:
                pass
