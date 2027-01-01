"""Provider-neutral chat turns and an OpenAI-compatible HTTP client."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Protocol

import httpx

from ..tools.spec import JSONValue

TOOL_CALL_IDS = ("server", "sequential")


def episode_call_id(index: int) -> str:

    return f"grpo-{index:04d}"


@dataclass(frozen=True, slots=True)
class ModelToolCall:
    call_id: str
    name: str
    arguments: object
    raw: Mapping[str, object] = field(default_factory=dict)
    validation_error: str | None = None


@dataclass(frozen=True, slots=True)
class ChatTurn:
    message: Mapping[str, object]
    content: str
    tool_calls: tuple[ModelToolCall, ...]
    raw: Mapping[str, object]
    model: str
    latency: float
    prompt_tokens: int = 0
    completion_tokens: int = 0


class ChatModel(Protocol):
    async def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, JSONValue]],
        *,
        tool_choice: str | Mapping[str, object] = "auto",
        seed: int | None = None,
    ) -> ChatTurn: ...


class ModelRequestError(RuntimeError):
    """A model endpoint could not produce a valid assistant turn."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_type: str | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_type = error_type
        self.retry_after = retry_after

    @property
    def is_context_overflow(self) -> bool:
        if self.status_code not in {400, 413}:
            return False
        text = f"{self.error_type or ''} {self}".lower()
        return any(
            marker in text
            for marker in (
                "context_length_exceeded",
                "exceed_context_size_error",
                "exceeds the available context size",
                "maximum context length",
                "maximum model length",
            )
        )

    @property
    def is_output_format_error(self) -> bool:
        """Whether the endpoint rejected deterministic model-generated syntax."""

        if self.status_code not in {400, 422, 500}:
            return False
        text = f"{self.error_type or ''} {self}".lower()
        return any(
            marker in text
            for marker in (
                "model produced output that does not match the expected",
                "failed to parse tool call",
                "failed to parse tool_calls",
                "invalid assistant tool call",
            )
        )

    @property
    def is_retryable(self) -> bool:
        return self.status_code == 429 or (
            self.status_code is not None and 500 <= self.status_code < 600
        )


class ContextBudgetExceeded(ModelRequestError):
    """An exact request token count exceeds the declared context allowance."""

    def __init__(self, prompt_tokens: int, context_tokens: int, output_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.context_tokens = context_tokens
        self.output_tokens = output_tokens
        super().__init__(
            f"request preflight exceeds the context budget: {prompt_tokens} prompt tokens > "
            f"{context_tokens - output_tokens} for {context_tokens} context tokens "
            f"and {output_tokens} reserved output tokens",
            status_code=413,
            error_type="context_length_exceeded",
        )


class OpenAICompatibleChatModel:
    """Provider-neutral client for an OpenAI-compatible chat-completions API.

    Authentication and provider-specific compatibility are explicit so the
    same adapter can be used for loopback llama.cpp servers and hosted APIs.
    Callers that run several logical agents may share ``async_client`` and
    ``async_limiter`` across instances to reuse connections and enforce one
    endpoint-wide concurrency ceiling.
    """

    def __init__(
        self,
        base_url: str,
        *,
        model: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 42,
        max_tokens: int = 1024,
        context_tokens: int | None = None,
        token_counter: Callable[[Mapping[str, object]], int] | None = None,
        timeout_seconds: float = 600.0,
        transport: httpx.BaseTransport | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        api_key: str | None = None,
        headers: Mapping[str, str] | None = None,
        send_seed: bool = True,
        send_response_format: bool = True,
        max_request_attempts: int = 3,
        retry_backoff_seconds: float = 1.0,
        async_client: httpx.AsyncClient | None = None,
        async_limiter: asyncio.Semaphore | None = None,
        extra_body: Mapping[str, JSONValue] | None = None,
        tool_call_ids: str = "server",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        if tool_call_ids not in TOOL_CALL_IDS:
            raise ValueError(f"tool_call_ids must be one of {', '.join(TOOL_CALL_IDS)}")
        self.tool_call_ids = tool_call_ids
        self._calls_named = 0
        self.temperature = temperature
        self.top_p = top_p
        self.seed = seed
        self.max_tokens = max_tokens
        if context_tokens is not None and context_tokens <= max_tokens:
            raise ValueError("context_tokens must exceed max_tokens")
        self.context_tokens = context_tokens
        self.token_counter = token_counter
        self.timeout_seconds = timeout_seconds
        self.transport = transport
        self.async_transport = async_transport or (
            transport if isinstance(transport, httpx.AsyncBaseTransport) else None
        )
        if api_key is not None and not api_key:
            raise ValueError("api_key must be non-empty when provided")
        self.api_key = api_key
        self.headers = {str(key): str(value) for key, value in dict(headers or {}).items()}
        if any(not key.strip() for key in self.headers):
            raise ValueError("HTTP header names must be non-empty")
        if api_key is not None and any(key.lower() == "authorization" for key in self.headers):
            raise ValueError("Authorization cannot be supplied through both api_key and headers")
        self.send_seed = bool(send_seed)
        self.send_response_format = bool(send_response_format)
        if max_request_attempts < 1:
            raise ValueError("max_request_attempts must be positive")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be non-negative")
        self.max_request_attempts = max_request_attempts
        self.retry_backoff_seconds = retry_backoff_seconds
        self.async_client = async_client
        self.async_limiter = async_limiter
        protected = {
            "model",
            "messages",
            "tools",
            "tool_choice",
            "temperature",
            "top_p",
            "seed",
            "max_tokens",
            "stream",
        }
        conflicting = protected & set(extra_body or {})
        if conflicting:
            raise ValueError(
                "extra_body cannot override core request fields: " + ", ".join(sorted(conflicting))
            )
        self.extra_body = dict(extra_body or {})
        self.model = model or self.discover_model()

    @property
    def request_headers(self) -> dict[str, str]:
        value = dict(self.headers)
        if self.api_key is not None:
            value["Authorization"] = f"Bearer {self.api_key}"
        return value

    def _url(self, route: str) -> str:
        base = self.base_url.rstrip("/")
        suffix = route.lstrip("/")
        if base.endswith("/v1"):
            return f"{base}/{suffix}"
        return f"{base}/v1/{suffix}"

    def discover_model(self) -> str:
        try:
            with httpx.Client(
                timeout=10,
                trust_env=False,
                transport=self.transport,
                headers=self.request_headers,
            ) as client:
                response = client.get(self._url("models"))
                response.raise_for_status()
                data = response.json().get("data", [])
        except (httpx.HTTPError, ValueError, TypeError, AttributeError) as exc:
            raise ModelRequestError(f"could not discover model: {exc}") from exc
        if not data or not isinstance(data[0], dict) or not data[0].get("id"):
            raise ModelRequestError("model endpoint returned no model identifier")
        return str(data[0]["id"])

    async def complete(
        self,
        messages: Sequence[Mapping[str, object]],
        tools: Sequence[Mapping[str, JSONValue]],
        *,
        tool_choice: str | Mapping[str, object] = "auto",
        seed: int | None = None,
    ) -> ChatTurn:
        """Request one assistant turn without blocking the event loop.

        Model discovery intentionally remains synchronous at construction so a
        configured client has a stable public ``model`` identifier before it
        is placed in an agent blueprint.
        """

        payload: dict[str, object] = {
            "model": self.model,
            "messages": list(messages),
            "tools": list(tools),
            "tool_choice": tool_choice,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "stream": False,
            **self.extra_body,
        }
        if self.send_seed:
            payload["seed"] = self.seed if seed is None else seed
        if tool_choice == "none" and self.send_response_format:
            payload["response_format"] = {"type": "json_object"}
        self._validate_request_size(payload)
        started = perf_counter()
        if self.async_limiter is None:
            raw = await self._post_async(payload)
        else:
            async with self.async_limiter:
                raw = await self._post_async(payload)
        return _chat_turn(raw, self.model, perf_counter() - started, self._call_namer())

    def _call_namer(self) -> Callable[[], str] | None:
        """With `tool_call_ids = "sequential"`, the next name for a tool call the server returned."""
        if self.tool_call_ids == "server":
            return None

        def name() -> str:
            self._calls_named += 1
            return episode_call_id(self._calls_named - 1)

        return name

    async def _post_async(self, payload: Mapping[str, object]) -> object:
        timeout = httpx.Timeout(self.timeout_seconds, connect=10)
        for attempt in range(self.max_request_attempts):
            try:
                if self.async_client is not None:
                    response = await self.async_client.post(
                        self._url("chat/completions"),
                        json=payload,
                        headers=self.request_headers,
                        timeout=timeout,
                    )
                else:
                    async with httpx.AsyncClient(
                        timeout=timeout,
                        trust_env=False,
                        transport=self.async_transport,
                        headers=self.request_headers,
                    ) as client:
                        response = await client.post(
                            self._url("chat/completions"),
                            json=payload,
                        )
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                error = _http_status_error(exc)
                if (
                    error.is_output_format_error
                    or not error.is_retryable
                    or attempt + 1 == self.max_request_attempts
                ):
                    raise error from exc
                await asyncio.sleep(self._retry_delay(attempt, error.retry_after))
            except httpx.RequestError as exc:
                if attempt + 1 == self.max_request_attempts:
                    raise ModelRequestError(f"model request failed: {exc}") from exc
                await asyncio.sleep(self._retry_delay(attempt, None))
            except ValueError as exc:
                raise ModelRequestError(f"model response was not valid JSON: {exc}") from exc
        raise AssertionError("unreachable request retry state")

    def _retry_delay(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(60.0, max(0.0, retry_after))
        return min(30.0, self.retry_backoff_seconds * (2**attempt))

    def _validate_request_size(self, payload: Mapping[str, object]) -> None:
        """Reject over-context requests before llama.cpp tokenizes them."""

        if self.context_tokens is None:
            return
        prompt_budget = self.context_tokens - self.max_tokens
        if self.token_counter is not None:
            counted = self.token_counter(payload)
            if counted <= prompt_budget:
                return
            raise ContextBudgetExceeded(counted, self.context_tokens, self.max_tokens)
        serialized = json.dumps(
            {
                "messages": payload.get("messages", []),
                "tools": payload.get("tools", []),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        character_limit = prompt_budget * 3
        if len(serialized) <= character_limit:
            return
        raise ModelRequestError(
            "request preflight exceeds the estimated context budget: "
            f"{len(serialized)} serialized characters > {character_limit} "
            f"for {self.context_tokens} context tokens and {self.max_tokens} "
            "reserved output tokens; no tokenizer was supplied, so this is an "
            "estimate at three characters per token",
            status_code=413,
            error_type="context_length_exceeded",
        )


def server_token_counter(
    base_url: str,
    *,
    timeout_seconds: float = 30.0,
    transport: httpx.BaseTransport | None = None,
) -> Callable[[Mapping[str, object]], int]:
    """Count a request's prompt tokens with the llama.cpp server that will serve it."""

    root = base_url.rstrip("/").removesuffix("/v1")
    timeout = httpx.Timeout(timeout_seconds, connect=10)

    def count(payload: Mapping[str, object]) -> int:
        try:
            with httpx.Client(timeout=timeout, transport=transport) as client:
                rendered = client.post(f"{root}/apply-template", json=dict(payload))
                rendered.raise_for_status()
                tokens = client.post(
                    f"{root}/tokenize",
                    json={"content": rendered.json()["prompt"], "add_special": True},
                )
                tokens.raise_for_status()
        except httpx.HTTPStatusError as exc:
            raise _http_status_error(exc) from exc
        except httpx.RequestError as exc:
            raise ModelRequestError(f"token count request failed: {exc}") from exc
        return len(tokens.json()["tokens"])

    return count


def template_prompt_ids(tokenizer) -> Callable[[Mapping[str, object]], list[int]]:
    """A request's prompt token ids as training renders them, for an SGLang server, which has no `/apply-template`."""

    def ids(payload: Mapping[str, object]) -> list[int]:
        return list(
            tokenizer.apply_chat_template(
                _decoded_history(payload["messages"]),
                tools=payload.get("tools") or None,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
                **dict(payload.get("chat_template_kwargs") or {}),
            )
        )

    return ids


def dsv41_prompt_ids(tokenizer, encoder) -> Callable[[Mapping[str, object]], list[int]]:
    """A request's prompt token ids as SGLang 0.5.21 renders DeepSeek-V4.1-Flash (`--tool-call-parser deepseekv41`)."""

    def tool(spec):
        function = dict(spec["function"])
        ordered = {
            name: function.pop(name)
            for name in ("name", "description", "parameters")
            if name in function
        }
        return {**spec, "function": {**ordered, **function}}

    def ids(payload: Mapping[str, object]) -> list[int]:
        messages = [
            {**message, "content": "" if message.get("content") is None else message["content"]}
            for message in _decoded_history(payload["messages"])
        ]
        if payload.get("tools"):
            if messages[0].get("role") != "system":
                messages.insert(0, {"role": "system", "content": ""})
            messages[0]["tools"] = [tool(spec) for spec in payload["tools"]]
        thinking = dict(payload.get("chat_template_kwargs") or {}).get("thinking", False)
        prompt = encoder.encode_messages(
            messages,
            thinking_mode="thinking" if thinking else "chat",
            reasoning_effort=encoder.DEFAULT_REASONING_EFFORT,
        )
        return list(tokenizer.encode(prompt))

    return ids


def _decoded_history(messages: Sequence[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """Messages with each assistant tool call's arguments decoded to an object, as SGLang's chat path decodes them.
    Arguments that are not a JSON object raise an output-format error."""

    def decoded(call):
        function = call.get("function") if isinstance(call, Mapping) else None
        if not isinstance(function, Mapping) or not isinstance(function.get("arguments"), str):
            return call
        try:
            arguments = json.loads(function["arguments"])
        except ValueError:
            arguments = None
        if not isinstance(arguments, dict):
            raise ModelRequestError(
                "Failed to parse tool call arguments as a JSON object", status_code=500
            )
        return {**call, "function": {**function, "arguments": arguments}}

    return [
        {**message, "tool_calls": [decoded(call) for call in message["tool_calls"]]}
        if message.get("role") == "assistant" and isinstance(message.get("tool_calls"), list)
        else message
        for message in messages
    ]


async def complete_async(
    model: ChatModel | OpenAICompatibleChatModel,
    messages: Sequence[Mapping[str, object]],
    tools: Sequence[Mapping[str, JSONValue]],
    *,
    tool_choice: str | Mapping[str, object] = "auto",
    seed: int | None = None,
) -> ChatTurn:
    """Await the single provider-neutral model API."""

    import inspect

    complete = model.complete
    kwargs: dict[str, object] = {"tool_choice": tool_choice}
    if seed is not None and "seed" in inspect.signature(complete).parameters:
        kwargs["seed"] = seed
    return await complete(messages, tools, **kwargs)


def _chat_turn(
    raw: object, configured_model: str, latency: float, call_id: Callable[[], str] | None = None
) -> ChatTurn:
    if not isinstance(raw, dict):
        raise ModelRequestError("model response is not a JSON object")
    choices = raw.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelRequestError("model response contains no assistant choice")
    raw_message = choices[0].get("message")
    if not isinstance(raw_message, dict):
        raise ModelRequestError("model choice contains no assistant message")
    message: dict[str, object] = dict(raw_message)
    message["role"] = "assistant"
    calls = _parse_tool_calls(message.get("tool_calls"), call_id)
    if calls:
        message["tool_calls"] = [dict(call.raw) for call in calls]
    content_value = message.get("content")
    content = content_value if isinstance(content_value, str) else ""
    usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
    return ChatTurn(
        message=message,
        content=content,
        tool_calls=calls,
        raw=raw,
        model=str(raw.get("model") or configured_model),
        latency=latency,
        prompt_tokens=_integer(usage.get("prompt_tokens")),
        completion_tokens=_integer(usage.get("completion_tokens")),
    )


def _http_status_error(exc: httpx.HTTPStatusError) -> ModelRequestError:
    detail = exc.response.text.strip()[:1000]
    error_type = None
    try:
        payload = exc.response.json()
    except ValueError:
        payload = None
    if isinstance(payload, Mapping) and isinstance(payload.get("error"), Mapping):
        value = payload["error"].get("type")
        error_type = str(value) if value is not None else None
    retry_after = None
    header = exc.response.headers.get("Retry-After")
    if header is not None:
        try:
            retry_after = float(header)
        except ValueError:
            retry_after = None
    return ModelRequestError(
        f"model HTTP {exc.response.status_code}: {detail}",
        status_code=exc.response.status_code,
        error_type=error_type,
        retry_after=retry_after,
    )


def _parse_tool_calls(
    value: object, call_id: Callable[[], str] | None = None
) -> tuple[ModelToolCall, ...]:
    """The assistant's tool calls."""
    if value is None:
        return ()
    if not isinstance(value, list):
        return (
            ModelToolCall(
                call_id() if call_id else "model-call-1",
                "",
                {},
                {"invalid_tool_calls": value},
                "assistant tool_calls must be an array",
            ),
        )
    parsed: list[ModelToolCall] = []
    for index, item in enumerate(value):
        if not isinstance(item, dict):
            parsed.append(
                ModelToolCall(
                    call_id() if call_id else f"model-call-{index + 1}",
                    "",
                    {},
                    {"invalid_tool_call": item},
                    "assistant tool call must be an object",
                )
            )
            continue
        function = item.get("function", item)
        name = call_id() if call_id else str(item.get("id") or f"model-call-{index + 1}")
        normalized = dict(item)
        normalized["id"] = name
        normalized.setdefault("type", "function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            parsed.append(
                ModelToolCall(
                    name,
                    "",
                    function.get("arguments", {}) if isinstance(function, dict) else {},
                    normalized,
                    "assistant tool call has no function name",
                )
            )
            continue
        parsed.append(
            ModelToolCall(
                name,
                str(function["name"]),
                function.get("arguments", {}),
                normalized,
            )
        )
    return tuple(parsed)


def _integer(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else 0
