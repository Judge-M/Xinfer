"""Shared Microsoft Agent Framework + AG-UI FastAPI application builder."""

from __future__ import annotations

import contextvars
import json
from typing import Any, Callable, Mapping, Sequence

from agent_framework import (
    Agent,
    AgentSession,
    BaseChatClient,
    ChatOptions,
    ChatResponse,
    ChatResponseUpdate,
    ContextProvider,
    FunctionInvocationLayer,
    Message,
    ResponseStream,
    SessionContext,
    SupportsAgentRun,
)
from agent_framework._middleware import ChatMiddlewareLayer
from agent_framework.ag_ui import add_agent_framework_fastapi_endpoint
from agent_framework.observability import ChatTelemetryLayer
from fastapi import FastAPI

from xinfer_agent.client_adapter import (
    GenerationParams,
    ModelTargetConfig,
    build_chat_client,
    configure_local_otel,
    current_timings_sink,
    current_xinfer_params,
)
from xinfer_agent.workspace_tools import current_workspace_root

current_model_target: contextvars.ContextVar[ModelTargetConfig] = contextvars.ContextVar(
    "current_model_target",
    default=ModelTargetConfig(provider="xinfer", model="default"),
)
current_system_prompt: contextvars.ContextVar[str] = contextvars.ContextVar("current_system_prompt", default="")
current_scratchpad_text: contextvars.ContextVar[str] = contextvars.ContextVar("current_scratchpad_text", default="")
current_extra_tools: contextvars.ContextVar[list[Any]] = contextvars.ContextVar("current_extra_tools", default=[])


class DynamicXinferChatClient(FunctionInvocationLayer, ChatMiddlewareLayer, ChatTelemetryLayer, BaseChatClient):
    """Delegates each turn to the user-selected Local Xinfer or BYOK Cloud chat client."""

    def __init__(
        self,
        local_xinfer_v1_url_getter: Callable[[], str],
        local_bearer_getter: Callable[[], str] = lambda: "",
    ) -> None:
        super().__init__()
        self._url_getter = local_xinfer_v1_url_getter
        self._bearer_getter = local_bearer_getter
        self._cache: dict[tuple[str, str, str, str], Any] = {}

    def _get_delegate(self) -> Any:
        target = current_model_target.get()
        local_url = self._url_getter()
        local_token = self._bearer_getter()
        key = (target.provider, target.model, target.base_url or local_url, target.api_key or local_token)
        delegate = self._cache.get(key)
        if delegate is None:
            delegate = build_chat_client(
                target=target,
                local_xinfer_v1_url=local_url,
                local_bearer_token=local_token,
            )
            self._cache[key] = delegate
        return delegate

    def _inner_get_response(
        self,
        *,
        messages: Sequence[Message],
        stream: bool,
        options: Mapping[str, Any],
        **kwargs: Any,
    ) -> Any:
        delegate = self._get_delegate()
        return delegate._inner_get_response(messages=messages, stream=stream, options=options, **kwargs)


class XinferContextProvider(ContextProvider):
    """Injects host MEMORY.md scratchpad, custom system instructions, and extra tools per turn."""

    def __init__(self, in_container: bool) -> None:
        super().__init__(source_id="xinfer-context")
        self.in_container = in_container

    async def before_run(
        self,
        *,
        agent: SupportsAgentRun,
        session: AgentSession,
        context: SessionContext,
        state: dict[str, Any],
    ) -> None:
        parts: list[str] = []
        custom_sys = (current_system_prompt.get() or "").strip()
        if custom_sys:
            parts.append(custom_sys)

        env_label = "Containerized Sandbox (/workspace)" if self.in_container else "Windows Host (Local Mode)"
        ws = (current_workspace_root.get() or "").strip()
        parts.append(
            f"Execution Environment: {env_label}."
            + (f" Active workspace: {ws}." if ws else " No workspace directory is mounted.")
        )

        scratchpad = (current_scratchpad_text.get() or "").strip()
        if scratchpad:
            parts.append(f"## Active Host Working Memory (MEMORY.md)\n{scratchpad}")

        if parts:
            context.extend_instructions(self.source_id, "\n\n".join(parts))

        extra = current_extra_tools.get() or []
        if extra:
            context.extend_tools(self.source_id, extra)


def mount_ag_ui_agent(
    app: FastAPI,
    *,
    local_xinfer_v1_url_getter: Callable[[], str],
    local_bearer_getter: Callable[[], str] = lambda: "",
    base_tools: Sequence[Any] = (),
    in_container: bool = False,
    path: str = "/chat-endpoint",
) -> Agent:
    """Mount add_agent_framework_fastapi_endpoint onto FastAPI with Xinfer dynamic routing."""
    configure_local_otel()
    client = DynamicXinferChatClient(local_xinfer_v1_url_getter, local_bearer_getter)
    agent = Agent(
        client=client,
        name="Xinfer Agent",
        description="Local-first Xinfer + BYOK agentic workbench powered by Microsoft Agent Framework.",
        instructions=(
            "You are Xinfer Agent, a helpful local-first AI coding and research assistant. "
            "Use available workspace, memory (recall_memory / save_memory / update_scratchpad), "
            "and Obsidian vault tools accurately when relevant. Respect security boundaries."
        ),
        tools=list(base_tools),
        context_providers=[XinferContextProvider(in_container=in_container)],
    )
    add_agent_framework_fastapi_endpoint(
        app=app,
        agent=agent,
        path=path,
        single_user=True,
    )
    return agent


def apply_forwarded_context(
    forwarded: dict[str, Any] | None,
    *,
    resolve_model_target: Callable[[dict[str, Any]], ModelTargetConfig],
    scratchpad_loader: Callable[[], str] | None = None,
    workspace_override: str | None = None,
    extra_tools: list[Any] | None = None,
) -> list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]]:
    """Bind per-request AG-UI forwardedProps cleanly to contextvars."""
    fp = forwarded if isinstance(forwarded, dict) else {}
    tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]] = []

    target = resolve_model_target(fp)
    params = GenerationParams.from_forwarded(fp.get("params") if isinstance(fp.get("params"), dict) else fp)
    sys_prompt = str(fp.get("systemPrompt") or fp.get("system_prompt") or "")
    ws = workspace_override if workspace_override is not None else str(fp.get("workspaceDir") or "")
    scratchpad = scratchpad_loader() if scratchpad_loader else str(fp.get("scratchpad") or "")

    tokens.append((current_model_target, current_model_target.set(target)))
    tokens.append((current_xinfer_params, current_xinfer_params.set(params)))
    tokens.append((current_timings_sink, current_timings_sink.set({})))
    tokens.append((current_system_prompt, current_system_prompt.set(sys_prompt)))
    tokens.append((current_workspace_root, current_workspace_root.set(ws)))
    tokens.append((current_scratchpad_text, current_scratchpad_text.set(scratchpad)))
    tokens.append((current_extra_tools, current_extra_tools.set(list(extra_tools or []))))
    return tokens


def reset_context_tokens(tokens: list[tuple[contextvars.ContextVar[Any], contextvars.Token[Any]]]) -> None:
    for var, tok in reversed(tokens):
        try:
            var.reset(tok)
        except Exception:
            pass


def inject_timings_before_run_finished(
    sse_chunk: bytes,
    sink: dict[str, Any] | None,
    emitted_flag: list[bool],
) -> bytes:
    """Insert AG-UI CUSTOM xinfer_timings frame immediately before RUN_FINISHED."""
    if not sink or emitted_flag[0]:
        return sse_chunk
    text = sse_chunk.decode("utf-8", errors="ignore")
    if '"RUN_FINISHED"' not in text:
        return sse_chunk
    pos = text.find('"type":"RUN_FINISHED"')
    if pos == -1:
        pos = text.find('"type": "RUN_FINISHED"')
    if pos == -1:
        return sse_chunk
    frame_start = text.rfind("data:", 0, pos)
    if frame_start == -1:
        frame_start = 0
    emitted_flag[0] = True
    custom_payload = json.dumps({"type": "CUSTOM", "name": "xinfer_timings", "value": sink})
    custom_frame = f"data: {custom_payload}\n\n"
    return (text[:frame_start] + custom_frame + text[frame_start:]).encode("utf-8")
