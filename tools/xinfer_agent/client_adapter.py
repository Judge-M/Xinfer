"""Model client factory, Xinfer HTTP sanitizer, reasoning parser, and local OTel tracing."""

from __future__ import annotations

import contextvars
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import httpx
from agent_framework import Content
from agent_framework.openai import OpenAIChatCompletionClient
from openai import AsyncOpenAI
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult

# Exact fields rejected or constrained by src/serve/openai_chat_request.cpp
_XINFER_ALLOWED_TOP_LEVEL_FIELDS = {
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "stop",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "max_completion_tokens",
    "max_tokens",
    "reasoning_effort",
    "enable_thinking",
    "preserve_thinking",
    "chat_template_kwargs",
    "stream",
    "stream_options",
    "timings_per_token",
    "return_progress",
    "response_format",
    "repetition_penalty",
    "cache_prompt",
    "prompt_cache_key",
    "prompt_cache_retention",
}

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


@dataclass
class GenerationParams:
    thinking: str = "model"  # "model" | "on" | "off"
    reasoning_effort: str = "model"  # "model" | "none" | "minimal" | "low" | "medium" | "high" | "max"
    use_custom_sampling: bool = False
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    min_p: float | None = None
    max_tokens: int | None = None
    seed: int | None = None

    @classmethod
    def from_forwarded(cls, data: dict[str, Any] | None) -> "GenerationParams":
        if not isinstance(data, dict):
            return cls()
        seed_raw = data.get("seed")
        parsed_seed: int | None = None
        if isinstance(seed_raw, int) and seed_raw >= 0:
            parsed_seed = seed_raw
        elif isinstance(seed_raw, str) and seed_raw.strip().isdigit():
            parsed_seed = int(seed_raw.strip())
        return cls(
            thinking=str(data.get("thinking") or "model"),
            reasoning_effort=str(data.get("reasoningEffort") or data.get("reasoning_effort") or "model"),
            use_custom_sampling=bool(data.get("useCustomSampling") or data.get("use_custom_sampling")),
            temperature=float(data["temperature"]) if data.get("temperature") is not None else None,
            top_p=float(data["topP"] if "topP" in data else data["top_p"])
            if (data.get("topP") is not None or data.get("top_p") is not None)
            else None,
            top_k=int(data["topK"] if "topK" in data else data["top_k"])
            if (data.get("topK") is not None or data.get("top_k") is not None)
            else None,
            min_p=float(data["minP"] if "minP" in data else data["min_p"])
            if (data.get("minP") is not None or data.get("min_p") is not None)
            else None,
            max_tokens=int(data["maxTokens"] if "maxTokens" in data else data["max_tokens"])
            if (data.get("maxTokens") is not None or data.get("max_tokens") is not None)
            else None,
            seed=parsed_seed,
        )


current_xinfer_params: contextvars.ContextVar[GenerationParams | None] = contextvars.ContextVar(
    "current_xinfer_params", default=None
)
current_timings_sink: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "current_timings_sink", default=None
)


class _JsonlSpanExporter(SpanExporter):
    """Writes OpenTelemetry spans locally to JSONL without any external SaaS dependency."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        lines: list[str] = []
        for span in spans:
            ctx = span.get_span_context()
            lines.append(
                json.dumps(
                    {
                        "name": span.name,
                        "trace_id": format(ctx.trace_id, "032x"),
                        "span_id": format(ctx.span_id, "016x"),
                        "start_time": span.start_time,
                        "end_time": span.end_time,
                        "status": span.status.status_code.name,
                        "attributes": dict(span.attributes or {}),
                    },
                    default=str,
                )
            )
        if lines:
            try:
                with self._lock, open(self.log_path, "a", encoding="utf-8") as fh:
                    fh.write("\n".join(lines) + "\n")
            except OSError:
                return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


_TRACING_INITIALIZED = False
_TRACING_LOCK = threading.Lock()


def configure_local_otel(log_dir: Path | str | None = None) -> None:
    """Initialize local OpenTelemetry tracing (JSONL + optional user-configured OTLP)."""
    global _TRACING_INITIALIZED
    with _TRACING_LOCK:
        if _TRACING_INITIALIZED:
            return
        if log_dir is None:
            local_app = os.environ.get("LOCALAPPDATA", "").strip()
            base = Path(local_app) / "Xinfer" / "logs" if local_app else Path.home() / ".local" / "share" / "Xinfer" / "logs"
        else:
            base = Path(log_dir)
        provider = TracerProvider(resource=Resource.create({"service.name": "xinfer-agent"}))
        provider.add_span_processor(BatchSpanProcessor(_JsonlSpanExporter(base / "agent-traces.jsonl")))
        otlp_ep = os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
        if otlp_ep:
            try:
                from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

                provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_ep)))
            except Exception:
                pass
        trace.set_tracer_provider(provider)
        _TRACING_INITIALIZED = True


def sanitize_xinfer_chat_payload(
    payload: dict[str, Any],
    params: GenerationParams | None = None,
) -> dict[str, Any]:
    """Strip OpenAI-specific fields that trigger reject_nonnull_unknown_members / validation errors on xinfer-serve."""
    cleaned: dict[str, Any] = {}
    for key, val in payload.items():
        if key not in _XINFER_ALLOWED_TOP_LEVEL_FIELDS or val is None:
            continue
        cleaned[key] = val

    # Clean stream_options to strictly allowed keys
    if isinstance(cleaned.get("stream_options"), dict):
        so = {
            k: v
            for k, v in cleaned["stream_options"].items()
            if k in {"include_usage", "include_obfuscation"} and v is not None
        }
        cleaned["stream_options"] = so
    if cleaned.get("stream"):
        cleaned["timings_per_token"] = True
        cleaned.setdefault("stream_options", {})["include_usage"] = True

    # Normalize image_url.detail (xinfer only accepts absent or "auto")
    msgs = cleaned.get("messages")
    if isinstance(msgs, list):
        for msg in msgs:
            if not isinstance(msg, dict):
                continue
            content = msg.get("content")
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "image_url":
                        img = part.get("image_url")
                        if isinstance(img, dict) and img.get("detail") not in (None, "auto"):
                            img["detail"] = "auto"

    # Inject UI-selected Xinfer controls only when targeting local Xinfer
    if params is not None:
        if params.thinking == "on":
            cleaned["enable_thinking"] = True
        elif params.thinking == "off":
            cleaned["enable_thinking"] = False

        if params.reasoning_effort and params.reasoning_effort != "model":
            cleaned["reasoning_effort"] = params.reasoning_effort

        if params.use_custom_sampling:
            if params.temperature is not None:
                cleaned["temperature"] = params.temperature
            if params.top_p is not None:
                cleaned["top_p"] = params.top_p
            if params.top_k is not None:
                cleaned["top_k"] = params.top_k
            if params.min_p is not None:
                cleaned["min_p"] = params.min_p
            if params.max_tokens is not None:
                cleaned["max_tokens"] = params.max_tokens
                cleaned.pop("max_completion_tokens", None)
            if params.seed is not None and params.seed >= 0:
                cleaned["seed"] = params.seed

    return cleaned


def xinfer_response_parser(delta: Any, existing_contents: Sequence[Content]) -> Sequence[Content]:
    """Capture delta.reasoning_content emitted by xinfer-serve as Agent Framework text_reasoning."""
    out = list(existing_contents)
    reasoning = getattr(delta, "reasoning_content", None)
    if not reasoning and hasattr(delta, "model_extra") and isinstance(delta.model_extra, dict):
        reasoning = delta.model_extra.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        out.insert(0, Content.from_text_reasoning(text=reasoning, merge_mode="append"))
    return out


class _TimingsTeeByteStream(httpx.AsyncByteStream):
    """Forwards upstream SSE bytes untouched while capturing trailing xinfer timings."""

    def __init__(self, inner: httpx.AsyncByteStream, sink: dict[str, Any] | None) -> None:
        self._inner = inner
        self._sink = sink
        self._buf = ""

    async def __aiter__(self):
        async for chunk in self._inner:
            if self._sink is not None and chunk:
                self._buf += chunk.decode("utf-8", errors="ignore")
                while "\n" in self._buf:
                    line, self._buf = self._buf.split("\n", 1)
                    s = line.strip()
                    if s.startswith("data:"):
                        raw_json = s[5:].strip()
                        if raw_json and raw_json != "[DONE]":
                            try:
                                obj = json.loads(raw_json)
                                if isinstance(obj, dict):
                                    if isinstance(obj.get("timings"), dict):
                                        self._sink["timings"] = obj["timings"]
                                    if isinstance(obj.get("usage"), dict):
                                        self._sink["usage"] = obj["usage"]
                            except Exception:
                                pass
            yield chunk

    async def aclose(self) -> None:
        await self._inner.aclose()


class XinferSanitizingTransport(httpx.AsyncBaseTransport):
    """Wraps httpx transport so OpenAIChatCompletionClient cleanly targets xinfer-swap."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None = None) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.rstrip("/").endswith("/chat/completions"):
            raw = request.content
            if raw:
                try:
                    parsed = json.loads(raw.decode("utf-8"))
                    if isinstance(parsed, dict):
                        sanitized = sanitize_xinfer_chat_payload(parsed, current_xinfer_params.get())
                        body_bytes = json.dumps(sanitized).encode("utf-8")
                        headers = dict(request.headers)
                        headers["content-length"] = str(len(body_bytes))
                        headers["content-type"] = "application/json"
                        request = httpx.Request(
                            method=request.method,
                            url=request.url,
                            headers=headers,
                            content=body_bytes,
                            extensions=request.extensions,
                        )
                except Exception:
                    pass

        response = await self._inner.handle_async_request(request)
        sink = current_timings_sink.get()
        if sink is not None and "text/event-stream" in response.headers.get("content-type", "").lower():
            return httpx.Response(
                status_code=response.status_code,
                headers=response.headers,
                stream=_TimingsTeeByteStream(response.stream, sink),
                extensions=response.extensions,
            )
        return response

    async def aclose(self) -> None:
        await self._inner.aclose()


@dataclass
class ModelTargetConfig:
    provider: str = "xinfer"  # "xinfer" | "openai" | "anthropic" | "gemini" | "custom"
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    headers: dict[str, str] = field(default_factory=dict)


def build_chat_client(
    target: ModelTargetConfig,
    local_xinfer_v1_url: str,
    local_bearer_token: str = "",
) -> Any:
    """Create the right Microsoft Agent Framework client for local Xinfer or BYOK cloud."""
    prov = (target.provider or "xinfer").strip().lower()
    model_id = (target.model or "").strip()

    if prov == "xinfer":
        base = (target.base_url or local_xinfer_v1_url).rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        headers = dict(target.headers)
        api_key = local_bearer_token or target.api_key or "xinfer-local"
        http_client = httpx.AsyncClient(
            transport=XinferSanitizingTransport(),
            timeout=httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0),
            headers=headers,
        )
        openai_client = AsyncOpenAI(
            api_key=api_key,
            base_url=base,
            http_client=http_client,
        )
        return OpenAIChatCompletionClient(
            model=model_id or "default",
            async_client=openai_client,
            response_parser=xinfer_response_parser,
        )

    if prov == "anthropic":
        from agent_framework_anthropic import AnthropicClient

        kwargs: dict[str, Any] = {
            "model": model_id or "claude-sonnet-4-20250514",
            "api_key": target.api_key,
        }
        if target.base_url.strip():
            kwargs["base_url"] = target.base_url.strip()
        return AnthropicClient(**kwargs)

    # OpenAI, Gemini (OpenAI-compatible endpoint), or user Custom OpenAI-compatible URL
    base_url = target.base_url.strip()
    if prov == "gemini" and not base_url:
        base_url = GEMINI_OPENAI_BASE_URL
    if prov == "openai" and not base_url:
        base_url = "https://api.openai.com/v1"

    openai_client = AsyncOpenAI(
        api_key=target.api_key or "sk-byok",
        base_url=base_url or None,
    )
    return OpenAIChatCompletionClient(
        model=model_id or "gpt-4o-mini",
        async_client=openai_client,
        response_parser=xinfer_response_parser,
    )
