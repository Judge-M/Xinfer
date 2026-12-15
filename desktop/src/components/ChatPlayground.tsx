import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AssistantRuntimeProvider,
  AttachmentPrimitive,
  CompositeAttachmentAdapter,
  ComposerPrimitive,
  SimpleImageAttachmentAdapter,
  SimpleTextAttachmentAdapter,
  ThreadPrimitive,
  fromThreadMessageLike,
  useAui,
  useAuiState,
  type ThreadMessage,
} from "@assistant-ui/react";
import { useAgUiRuntime, type UseAgUiThreadListAdapter } from "@assistant-ui/react-ag-ui";
import { HttpAgent } from "@ag-ui/client";
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  Brain,
  Container,
  Download,
  FolderOpen,
  MessageSquare,
  MessageSquarePlus,
  PanelLeft,
  PanelRight,
  Paperclip,
  Pencil,
  Pin,
  PinOff,
  Search,
  Settings,
  SlidersHorizontal,
  Sparkles,
  Square,
  Terminal,
  Trash2,
  X,
} from "lucide-react";
import type {
  AgentConnectionInfo,
  AgentThreadRecord,
  ByokModelOption,
  ChatGenerationParams,
  ChatMessage,
  ChatTimings,
  DockerStatus,
  ExecutionMode,
  ModelProviderKind,
  SwapModel,
  SwapStatus,
  ThinkingMode,
} from "../types";
import type { PreviewArtifact } from "./MarkdownRenderer";
import { agentApi, authHeaders, pickNativeFolder } from "./agent/agentApi";
import {
  InterruptApprovalBanner,
  UserEditComposerView,
  UserMessageView,
  createAssistantMessageView,
} from "./agent/AgentMessageParts";

interface ChatPlaygroundProps {
  swapUrl: string;
  models: SwapModel[];
  byokModels: ByokModelOption[];
  status: SwapStatus | null;
  selectedModel: string;
  onSelectModel: (id: string) => void;
  onOpenModelsTab: () => void;
  onOpenSettingsTab: () => void;
  agentConn: AgentConnectionInfo | null;
  defaultMode: ExecutionMode;
  defaultWorkspaceDir: string;
  onWorkspaceUpdated?: (dir: string) => void;
}

const LEGACY_STORAGE_KEY = "xinfer.chats.v1";
const LEGACY_MIGRATED_KEY = "xinfer.chats.migrated.v1";

const DEFAULT_SYSTEM_PROMPT =
  "You are Xinfer Agent, a helpful local-first AI assistant running on Windows with Microsoft Agent Framework.";

const DEFAULT_PARAMS: ChatGenerationParams = {
  thinking: "model",
  reasoningEffort: "model",
  useCustomSampling: false,
  temperature: 0.7,
  topP: 0.9,
  topK: 40,
  minP: 0.0,
  maxTokens: 4096,
  seed: "",
};

const SYSTEM_PRESETS = [
  { label: "General", prompt: DEFAULT_SYSTEM_PROMPT },
  {
    label: "Concise Coder",
    prompt:
      "You are an expert software engineer. Give direct, bug-free solutions, cite exact files/lines you verify, and avoid filler.",
  },
  {
    label: "Deep Reasoner",
    prompt:
      "Analyze problems methodically step-by-step, verify edge cases, and present a clear, structured final answer.",
  },
];

const STARTER_PROMPTS = [
  {
    title: "Workspace Code Task",
    subtitle: "Inspect files and make verified edits inside /workspace",
    prompt: "List the files in the active workspace and summarize the architecture cleanly.",
  },
  {
    title: "Memory & Obsidian Recall",
    subtitle: "Check Tier 1 working memory and Tier 2 QMD notes",
    prompt: "Check recall_memory and search_vault for any notes relevant to our active project.",
  },
  {
    title: "Write C++ / CUDA Kernel",
    subtitle: "Draft a fast Blackwell-optimized CUDA helper",
    prompt:
      "Write a clean, well-commented CUDA C++ RMSNorm kernel targeting compute capability 12.0 (RTX 5080 Blackwell) with vectorized float4 loads.",
  },
  {
    title: "Interactive HTML Preview",
    subtitle: "Generate HTML/SVG rendered directly in live Artifact Preview",
    prompt:
      "Create a single self-contained interactive HTML/SVG GPU memory & KV-cache breakdown card cleanly using dark-mode styling.",
  },
];

const uid = (): string => `thr-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

function createBlankThread(
  modelId: string,
  provider: ModelProviderKind,
  mode: ExecutionMode,
  workspaceDir: string,
  systemPrompt = DEFAULT_SYSTEM_PROMPT,
): AgentThreadRecord {
  const now = Date.now();
  return {
    id: uid(),
    title: "New Chat",
    pinned: false,
    provider,
    modelId,
    mode,
    workspaceDir,
    systemPrompt,
    params: { ...DEFAULT_PARAMS },
    messages: [],
    createdAt: now,
    updatedAt: now,
  };
}

function parseProviderAndModel(combinedId: string, byokModels: ByokModelOption[]): {
  provider: ModelProviderKind;
  model: string;
} {
  const byokMatch = byokModels.find((b) => b.id === combinedId);
  if (byokMatch) {
    return { provider: byokMatch.provider, model: byokMatch.model };
  }
  const colonIdx = combinedId.indexOf(":");
  if (colonIdx > 0) {
    const pref = combinedId.slice(0, colonIdx);
    if (pref === "openai" || pref === "anthropic" || pref === "gemini" || pref === "custom") {
      return { provider: pref, model: combinedId.slice(colonIdx + 1) };
    }
  }
  return { provider: "xinfer", model: combinedId };
}

function groupByDate(threads: AgentThreadRecord[]) {
  const pinned: AgentThreadRecord[] = [];
  const today: AgentThreadRecord[] = [];
  const yesterday: AgentThreadRecord[] = [];
  const week: AgentThreadRecord[] = [];
  const older: AgentThreadRecord[] = [];

  const startToday = new Date();
  startToday.setHours(0, 0, 0, 0);
  const todayMs = startToday.getTime();
  const yesterdayMs = todayMs - 86_400_000;
  const weekMs = todayMs - 7 * 86_400_000;

  const sorted = [...threads].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const s of sorted) {
    if (s.pinned) pinned.push(s);
    else if (s.updatedAt >= todayMs) today.push(s);
    else if (s.updatedAt >= yesterdayMs) yesterday.push(s);
    else if (s.updatedAt >= weekMs) week.push(s);
    else older.push(s);
  }

  return [
    { label: "Pinned", items: pinned },
    { label: "Today", items: today },
    { label: "Yesterday", items: yesterday },
    { label: "Previous 7 Days", items: week },
    { label: "Older", items: older },
  ].filter((g) => g.items.length > 0);
}

function legacyChatMessagesToThreadMessages(msgs: ChatMessage[]): ThreadMessage[] {
  return msgs.map((m, idx) => {
    const parts: Array<
      | { type: "text"; text: string }
      | { type: "reasoning"; text: string }
      | { type: "image"; image: string }
    > = [];
    if (m.role === "assistant" && m.reasoning) {
      parts.push({ type: "reasoning", text: m.reasoning });
    }
    if (m.images && m.images.length > 0) {
      for (const img of m.images) {
        parts.push({ type: "image", image: img.dataUrl });
      }
    }
    const textBody = m.content || "";
    if (textBody || parts.length === 0) {
      parts.push({ type: "text", text: textBody });
    }
    return fromThreadMessageLike(
      {
        id: m.id || `legacy-${idx}`,
        role: m.role === "system" ? "system" : m.role === "assistant" ? "assistant" : "user",
        content: parts,
        createdAt: new Date(m.createdAt || Date.now()),
      },
      m.id || `legacy-${idx}`,
      { type: "complete", reason: "stop" },
    );
  });
}

function threadMessagesToStoredChatMessages(msgs: readonly ThreadMessage[]): ChatMessage[] {
  return msgs.map((m) => {
    let text = "";
    let reasoning = "";
    for (const part of m.content) {
      if (part.type === "text") text += (text ? "\n" : "") + part.text;
      else if (part.type === "reasoning") reasoning += (reasoning ? "\n" : "") + part.text;
    }
    return {
      id: m.id,
      role: m.role === "user" ? "user" : m.role === "system" ? "system" : "assistant",
      content: text,
      ...(reasoning ? { reasoning } : {}),
      createdAt: m.createdAt ? m.createdAt.getTime() : Date.now(),
    };
  });
}

function extractTextFromThreadMessage(m: ThreadMessage): string {
  return m.content
    .filter((p): p is { type: "text"; text: string } => p.type === "text")
    .map((p) => p.text)
    .join("\n");
}

function ComposerAttachmentPill() {
  return (
    <AttachmentPrimitive.Root className="owui-attach-chip">
      <Paperclip size={12} />
      <AttachmentPrimitive.Name />
      <AttachmentPrimitive.Remove className="owui-attach-remove" title="Remove">
        <X size={12} />
      </AttachmentPrimitive.Remove>
    </AttachmentPrimitive.Root>
  );
}

function ComposerInputAutoSend({ disabled }: { disabled: boolean }) {
  const isRunning = useAuiState((s) => s.thread.isRunning);
  return (
    <div className="owui-composer-controls-right">
      {isRunning ? (
        <ComposerPrimitive.Cancel className="owui-send-btn stop" title="Stop generation">
          <Square size={14} />
        </ComposerPrimitive.Cancel>
      ) : (
        <ComposerPrimitive.Send
          className="owui-send-btn"
          title="Send message"
          disabled={disabled}
        >
          <ArrowUp size={16} />
        </ComposerPrimitive.Send>
      )}
    </div>
  );
}

function ThreadAutoPersist({
  activeSession,
  temporaryChat,
  onPersistMessages,
}: {
  activeSession: AgentThreadRecord;
  temporaryChat: boolean;
  onPersistMessages: (threadId: string, messages: readonly ThreadMessage[], autoTitle?: string) => void;
}) {
  const messages = useAuiState((s) => s.thread.messages);
  const isRunning = useAuiState((s) => s.thread.isRunning);
  const lastSignatureRef = useRef<string>("");

  useEffect(() => {
    if (temporaryChat || isRunning || messages.length === 0) return;
    const sig = `${activeSession.id}:${messages.length}:${messages
      .map((m) => `${m.id}:${m.content.length}:${extractTextFromThreadMessage(m).length}`)
      .join("|")}`;
    if (sig === lastSignatureRef.current) return;
    lastSignatureRef.current = sig;

    const firstUser = messages.find((m) => m.role === "user");
    const firstText = firstUser ? extractTextFromThreadMessage(firstUser).trim() : "";
    const autoTitle =
      activeSession.title === "New Chat" && firstText
        ? firstText.slice(0, 48) + (firstText.length > 48 ? "..." : "")
        : undefined;

    onPersistMessages(activeSession.id, messages, autoTitle);
  }, [activeSession.id, activeSession.title, isRunning, messages, onPersistMessages, temporaryChat]);

  return null;
}

function WelcomeStarterButton({
  title,
  subtitle,
  prompt,
  disabled,
}: {
  title: string;
  subtitle: string;
  prompt: string;
  disabled: boolean;
}) {
  const aui = useAui();
  return (
    <button
      type="button"
      className="owui-starter-card"
      disabled={disabled}
      onClick={() => aui.thread().append(prompt)}
    >
      <div className="owui-starter-title">{title}</div>
      <div className="owui-starter-sub">{subtitle}</div>
    </button>
  );
}

export function ChatPlayground({
  models,
  byokModels,
  status,
  selectedModel,
  onSelectModel,
  onOpenModelsTab,
  onOpenSettingsTab,
  agentConn,
  defaultMode,
  defaultWorkspaceDir,
  onWorkspaceUpdated,
}: ChatPlaygroundProps) {
  const initialSelection = selectedModel || models[0]?.id || byokModels[0]?.id || "";
  const initialParsed = parseProviderAndModel(initialSelection, byokModels);

  const [threads, setThreads] = useState<AgentThreadRecord[]>(() => [
    createBlankThread(initialSelection, initialParsed.provider, defaultMode, defaultWorkspaceDir),
  ]);
  const [activeId, setActiveId] = useState<string>(() => threads[0].id);
  const [temporaryChat, setTemporaryChat] = useState(false);
  const [tempSession, setTempSession] = useState<AgentThreadRecord>(() =>
    createBlankThread(initialSelection, initialParsed.provider, defaultMode, defaultWorkspaceDir),
  );

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");
  const [artifactPreview, setArtifactPreview] = useState<PreviewArtifact | null>(null);

  const [dockerStatus, setDockerStatus] = useState<DockerStatus | null>(null);
  const [dockerErrorBanner, setDockerErrorBanner] = useState<string>("");
  const [timingsByRun, setTimingsByRun] = useState<Record<string, ChatTimings>>({});

  const activeSession = useMemo(() => {
    if (temporaryChat) return tempSession;
    return threads.find((s) => s.id === activeId) ?? threads[0];
  }, [temporaryChat, tempSession, threads, activeId]);

  const effectiveModel =
    selectedModel || activeSession?.modelId || models[0]?.id || byokModels[0]?.id || "";
  const resolvedTarget = useMemo(
    () => parseProviderAndModel(effectiveModel, byokModels),
    [effectiveModel, byokModels],
  );
  const currentMode: ExecutionMode = activeSession?.mode || defaultMode || "container";
  const currentWorkspace = activeSession?.workspaceDir || defaultWorkspaceDir || "";

  const liveRequestContextRef = useRef({
    provider: resolvedTarget.provider,
    model: resolvedTarget.model,
    mode: currentMode,
    workspaceDir: currentWorkspace,
    systemPrompt: activeSession?.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
    params: activeSession?.params ?? DEFAULT_PARAMS,
    agentToken: agentConn?.agent_token ?? "",
  });
  liveRequestContextRef.current = {
    provider: resolvedTarget.provider,
    model: resolvedTarget.model,
    mode: currentMode,
    workspaceDir: currentWorkspace,
    systemPrompt: activeSession?.systemPrompt ?? DEFAULT_SYSTEM_PROMPT,
    params: activeSession?.params ?? DEFAULT_PARAMS,
    agentToken: agentConn?.agent_token ?? "",
  };

  const refreshDockerStatus = useCallback(async () => {
    if (!agentConn?.agent_url) return;
    try {
      const dkr = await agentApi.dockerStatus(agentConn);
      setDockerStatus(dkr);
      if (dkr.docker_running) setDockerErrorBanner("");
    } catch {
      // Host agent offline
    }
  }, [agentConn]);

  useEffect(() => {
    void refreshDockerStatus();
  }, [refreshDockerStatus, currentMode]);

  useEffect(() => {
    if (!agentConn?.agent_url || !agentConn.running) return;
    let cancelled = false;

    const bootstrapThreads = async () => {
      try {
        if (!localStorage.getItem(LEGACY_MIGRATED_KEY)) {
          const rawLegacy = localStorage.getItem(LEGACY_STORAGE_KEY);
          if (rawLegacy) {
            try {
              const parsed = JSON.parse(rawLegacy);
              if (Array.isArray(parsed) && parsed.length > 0) {
                await agentApi.migrateLegacyChats(agentConn, parsed);
              }
            } catch {
              // Ignore corrupt legacy JSON
            }
          }
          localStorage.setItem(LEGACY_MIGRATED_KEY, "1");
        }

        const loaded = await agentApi.listThreads(agentConn);
        if (cancelled) return;
        if (loaded.length > 0) {
          setThreads(loaded);
          setActiveId((prev) => (loaded.some((t) => t.id === prev) ? prev : loaded[0].id));
        } else {
          const created = await agentApi.upsertThread(agentConn, threads[0]);
          if (!cancelled) {
            setThreads([created]);
            setActiveId(created.id);
          }
        }
      } catch {
        // Transient startup race
      }
    };

    void bootstrapThreads();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [agentConn?.agent_url, agentConn?.agent_token, agentConn?.running]);

  const updateActiveSession = useCallback(
    (updater: (prev: AgentThreadRecord) => AgentThreadRecord, syncBackend = true) => {
      if (temporaryChat) {
        setTempSession((prev) => updater(prev));
        return;
      }
      setThreads((prev) =>
        prev.map((s) => {
          if (s.id !== activeSession.id) return s;
          const next = updater(s);
          if (syncBackend && agentConn?.running) {
            void agentApi.upsertThread(agentConn, next).catch(() => {});
          }
          return next;
        }),
      );
    },
    [activeSession.id, agentConn, temporaryChat],
  );

  useEffect(() => {
    if (selectedModel && activeSession && activeSession.modelId !== selectedModel) {
      updateActiveSession((s) => ({
        ...s,
        modelId: selectedModel,
        provider: parseProviderAndModel(selectedModel, byokModels).provider,
      }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedModel]);

  const persistMessages = useCallback(
    (threadId: string, messages: readonly ThreadMessage[], autoTitle?: string) => {
      const converted = threadMessagesToStoredChatMessages(messages);
      setThreads((prev) =>
        prev.map((s) => {
          if (s.id !== threadId) return s;
          const next: AgentThreadRecord = {
            ...s,
            title: autoTitle ?? s.title,
            updatedAt: Date.now(),
            messages: converted,
          };
          if (agentConn?.running) {
            void agentApi.upsertThread(agentConn, next).catch(() => {});
          }
          return next;
        }),
      );
    },
    [agentConn],
  );

  const agUiUrl = `${agentConn?.agent_url || "http://127.0.0.1:8090"}/chat-endpoint`;
  const agUiAgent = useMemo(() => {
    const customFetch = async (url: string, init: RequestInit): Promise<Response> => {
      const ctx = liveRequestContextRef.current;
      let nextBody = init.body;
      if (typeof init.body === "string") {
        try {
          const parsed = JSON.parse(init.body) as Record<string, unknown>;
          parsed.forwardedProps = {
            ...(typeof parsed.forwardedProps === "object" && parsed.forwardedProps
              ? (parsed.forwardedProps as Record<string, unknown>)
              : {}),
            provider: ctx.provider,
            model: ctx.model,
            mode: ctx.mode,
            workspaceDir: ctx.workspaceDir,
            systemPrompt: ctx.systemPrompt,
            params: ctx.params,
          };
          nextBody = JSON.stringify(parsed);
        } catch {
          // Keep original body
        }
      }
      const res = await fetch(url, {
        ...init,
        headers: {
          "Content-Type": "application/json",
          ...(init.headers as Record<string, string> | undefined),
          ...authHeaders(ctx.agentToken),
        },
        body: nextBody,
      });
      if (!res.ok) {
        const cloneText = await res.clone().text().catch(() => "");
        try {
          const errJson = JSON.parse(cloneText) as { code?: string; message?: string };
          if (errJson.code === "DOCKER_UNAVAILABLE") {
            setDockerErrorBanner(errJson.message || "Docker Desktop is not running.");
            void refreshDockerStatus();
            throw new Error(errJson.message || "Docker Desktop is not running.");
          }
          if (errJson.message) {
            throw new Error(errJson.message);
          }
        } catch (inner) {
          if (inner instanceof Error && inner.message && !inner.message.startsWith("Unexpected token")) {
            throw inner;
          }
        }
      }
      return res;
    };

    const agent = new HttpAgent({
      url: agUiUrl,
      threadId: activeSession.id,
      fetch: customFetch,
    });
    agent.subscribe({
      onCustomEvent: ({ event, input }) => {
        if (event.name === "xinfer_timings" && event.value && typeof event.value === "object") {
          const val = event.value as {
            timings?: {
              prompt_per_second?: number;
              predicted_per_second?: number;
              cache_n?: number;
              draft_n?: number;
              draft_n_accepted?: number;
              prompt_n?: number;
              predicted_n?: number;
            };
            usage?: { prompt_tokens?: number; completion_tokens?: number };
          };
          const runId = input?.runId || "";
          if (runId && val.timings) {
            setTimingsByRun((prev) => ({
              ...prev,
              [runId]: {
                promptPerSecond: val.timings?.prompt_per_second,
                decodePerSecond: val.timings?.predicted_per_second,
                cachedTokens: val.timings?.cache_n,
                draftTokens: val.timings?.draft_n,
                acceptedTokens: val.timings?.draft_n_accepted,
                promptTokens: val.usage?.prompt_tokens ?? val.timings?.prompt_n,
                completionTokens: val.usage?.completion_tokens ?? val.timings?.predicted_n,
              },
            }));
          }
        }
      },
    });
    return agent;
  }, [agUiUrl, activeSession.id, refreshDockerStatus]);

  const attachmentAdapter = useMemo(
    () =>
      new CompositeAttachmentAdapter([
        new SimpleImageAttachmentAdapter(),
        new SimpleTextAttachmentAdapter(),
      ]),
    [],
  );

  const threadListAdapter = useMemo<UseAgUiThreadListAdapter>(
    () => ({
      threadId: temporaryChat ? `temp-${tempSession.id}` : activeSession.id,
      threads: threads.map((t) => ({
        status: "regular" as const,
        id: t.id,
        title: t.title,
      })),
      onSwitchToNewThread: async () => {
        const fresh = createBlankThread(
          effectiveModel,
          resolvedTarget.provider,
          currentMode,
          currentWorkspace,
        );
        setTemporaryChat(false);
        setThreads((prev) => [fresh, ...prev]);
        setActiveId(fresh.id);
        if (agentConn?.running) {
          await agentApi.upsertThread(agentConn, fresh).catch(() => {});
        }
      },
      onSwitchToThread: async (tid) => {
        setTemporaryChat(false);
        setActiveId(tid);
        const found = threads.find((t) => t.id === tid);
        if (found?.modelId) onSelectModel(found.modelId);
        return {
          messages: found ? legacyChatMessagesToThreadMessages(found.messages) : [],
        };
      },
      onRename: async (tid, newTitle) => {
        setThreads((prev) =>
          prev.map((t) => {
            if (t.id !== tid) return t;
            const next = { ...t, title: newTitle };
            if (agentConn?.running) void agentApi.upsertThread(agentConn, next).catch(() => {});
            return next;
          }),
        );
      },
      onDelete: async (tid) => {
        if (agentConn?.running) void agentApi.deleteThread(agentConn, tid).catch(() => {});
        setThreads((prev) => {
          const remaining = prev.filter((s) => s.id !== tid);
          if (remaining.length === 0) {
            const fresh = createBlankThread(
              effectiveModel,
              resolvedTarget.provider,
              currentMode,
              currentWorkspace,
            );
            setActiveId(fresh.id);
            return [fresh];
          }
          if (tid === activeId) setActiveId(remaining[0].id);
          return remaining;
        });
      },
    }),
    [
      activeId,
      activeSession.id,
      agentConn,
      currentMode,
      currentWorkspace,
      effectiveModel,
      onSelectModel,
      resolvedTarget.provider,
      tempSession.id,
      temporaryChat,
      threads,
    ],
  );

  const runtime = useAgUiRuntime({
    agent: agUiAgent,
    showThinking: true,
    adapters: {
      attachments: attachmentAdapter,
      threadList: threadListAdapter,
    },
    onError: (err) => {
      if (String(err.message).toLowerCase().includes("docker")) {
        setDockerErrorBanner(err.message);
      }
    },
  });

  const lastHydratedThreadRef = useRef<string>("");
  useEffect(() => {
    const key = temporaryChat ? `temp-${tempSession.id}` : activeSession.id;
    if (lastHydratedThreadRef.current === key) return;
    lastHydratedThreadRef.current = key;
    const initialMsgs = activeSession?.messages ?? [];
    if (initialMsgs.length > 0) {
      runtime.thread.import(
        legacyChatMessagesToThreadMessages(initialMsgs) as never,
      );
    }
  }, [activeSession, runtime, tempSession.id, temporaryChat]);

  const AssistantMessage = useMemo(
    () => createAssistantMessageView(setArtifactPreview, effectiveModel || "Xinfer Agent", timingsByRun),
    [effectiveModel, timingsByRun],
  );

  const filteredGroups = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const matched = q
      ? threads.filter(
          (s) =>
            s.title.toLowerCase().includes(q) ||
            s.messages.some((m) => m.content.toLowerCase().includes(q)),
        )
      : threads;
    return groupByDate(matched);
  }, [threads, searchQuery]);

  const togglePinSession = (id: string) => {
    setThreads((prev) =>
      prev.map((s) => {
        if (s.id !== id) return s;
        const next = { ...s, pinned: !s.pinned };
        if (agentConn?.running) void agentApi.upsertThread(agentConn, next).catch(() => {});
        return next;
      }),
    );
  };

  const commitRename = (id: string) => {
    const clean = renameValue.trim();
    if (clean) {
      void threadListAdapter.onRename?.(id, clean);
    }
    setRenamingId(null);
  };

  const exportMarkdown = (session: AgentThreadRecord) => {
    const lines: string[] = [`# ${session.title}`, `Model: \`${session.modelId}\`\n`];
    if (session.systemPrompt.trim()) {
      lines.push(`**System:** ${session.systemPrompt.trim()}\n---\n`);
    }
    for (const m of session.messages) {
      lines.push(`## ${m.role === "user" ? "User" : "Assistant"}`);
      if (m.reasoning) {
        lines.push(`<details><summary>Reasoning</summary>\n\n${m.reasoning}\n\n</details>\n`);
      }
      lines.push(`${m.content}\n`);
    }
    const blob = new Blob([lines.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${session.title.replace(/[^a-z0-9_-]+/gi, "-").toLowerCase() || "chat"}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const cycleThinking = () => {
    const order: ThinkingMode[] = ["model", "on", "off"];
    const next = order[(order.indexOf(activeSession.params.thinking) + 1) % order.length];
    updateActiveSession((s) => ({ ...s, params: { ...s.params, thinking: next } }));
  };

  const showDockerUnavailableBanner =
    currentMode === "container" &&
    ((dockerStatus !== null && !dockerStatus.docker_running) || Boolean(dockerErrorBanner));

  const activeSwapModel = models.find((m) => m.id === effectiveModel);

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <ThreadAutoPersist
        activeSession={activeSession}
        temporaryChat={temporaryChat}
        onPersistMessages={persistMessages}
      />

      <div className="owui-shell">
        {sidebarOpen && (
          <aside className="owui-sidebar">
            <div className="owui-sidebar-top">
              <button
                type="button"
                className="btn primary owui-new-chat-btn"
                onClick={() => void threadListAdapter.onSwitchToNewThread?.()}
              >
                <MessageSquarePlus size={15} />
                <span>New Chat</span>
              </button>
            </div>

            <div className="owui-search-wrap">
              <Search size={14} className="owui-search-icon" />
              <input
                className="owui-search-input"
                placeholder="Search chats..."
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
            </div>

            <div className="owui-chat-list">
              {filteredGroups.map((group) => (
                <div key={group.label} className="owui-chat-group">
                  <div className="owui-chat-group-label">{group.label}</div>
                  {group.items.map((s) => {
                    const isActive = !temporaryChat && s.id === activeSession.id;
                    return (
                      <div
                        key={s.id}
                        className={`owui-chat-item ${isActive ? "active" : ""}`}
                        onClick={() => {
                          void runtime.threads.switchToThread(s.id);
                        }}
                      >
                        {renamingId === s.id ? (
                          <input
                            autoFocus
                            className="owui-rename-input"
                            value={renameValue}
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => setRenameValue(e.target.value)}
                            onBlur={() => commitRename(s.id)}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") commitRename(s.id);
                              if (e.key === "Escape") setRenamingId(null);
                            }}
                          />
                        ) : (
                          <>
                            <MessageSquare size={13} className="owui-chat-item-icon" />
                            <span className="owui-chat-item-title" title={s.title}>
                              {s.title}
                            </span>
                            <div className="owui-chat-item-actions" onClick={(e) => e.stopPropagation()}>
                              <button
                                type="button"
                                title={s.pinned ? "Unpin" : "Pin"}
                                onClick={() => togglePinSession(s.id)}
                              >
                                {s.pinned ? <PinOff size={12} /> : <Pin size={12} />}
                              </button>
                              <button
                                type="button"
                                title="Rename"
                                onClick={() => {
                                  setRenamingId(s.id);
                                  setRenameValue(s.title);
                                }}
                              >
                                <Pencil size={12} />
                              </button>
                              <button
                                type="button"
                                title="Delete"
                                onClick={() => void threadListAdapter.onDelete?.(s.id)}
                              >
                                <Trash2 size={12} />
                              </button>
                            </div>
                          </>
                        )}
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </aside>
        )}

        <div className="owui-main">
          <header className="owui-topbar">
            <div className="row">
              <button
                type="button"
                className="owui-icon-btn"
                title={sidebarOpen ? "Hide chat history" : "Show chat history"}
                onClick={() => setSidebarOpen((v) => !v)}
              >
                <PanelLeft size={16} />
              </button>

              <div className="owui-model-picker">
                <span
                  className={`owui-status-dot ${
                    resolvedTarget.provider !== "xinfer"
                      ? "ok"
                      : activeSwapModel?.loaded
                        ? "ok"
                        : status?.loading_model === effectiveModel && effectiveModel
                          ? "warn"
                          : ""
                  }`}
                />
                <select
                  className="owui-model-select"
                  value={effectiveModel}
                  onChange={(e) => onSelectModel(e.target.value)}
                >
                  {models.length === 0 && byokModels.length === 0 && (
                    <option value="">No registered or BYOK models</option>
                  )}
                  {models.length > 0 && (
                    <optgroup label="Local Xinfer (xinfer-swap)">
                      {models.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.id}
                          {m.loaded ? " · Active" : ""}
                          {m.uncensored ? " · Uncensored" : ""}
                        </option>
                      ))}
                    </optgroup>
                  )}
                  {byokModels.length > 0 && (
                    <optgroup label="Cloud BYOK Models">
                      {byokModels.map((b) => (
                        <option key={b.id} value={b.id}>
                          {b.provider.toUpperCase()} · {b.model}
                        </option>
                      ))}
                    </optgroup>
                  )}
                </select>
              </div>

              <button
                type="button"
                className={`owui-mode-pill ${currentMode === "container" ? "containerized" : "local"}`}
                title="Toggle execution runtime between Containerized Docker Sandbox (Default) and Windows Host Local Mode"
                onClick={() => {
                  const nextMode: ExecutionMode = currentMode === "container" ? "local" : "container";
                  updateActiveSession((s) => ({ ...s, mode: nextMode }));
                  if (nextMode === "local") setDockerErrorBanner("");
                }}
              >
                {currentMode === "container" ? <Container size={13} /> : <Terminal size={13} />}
                <span>{currentMode === "container" ? "Containerized" : "Local Mode"}</span>
              </button>

              <button
                type="button"
                className="owui-workspace-pill"
                title={currentWorkspace || "Select project folder mounted into /workspace"}
                onClick={async () => {
                  const picked = await pickNativeFolder(currentWorkspace, "Select Workspace Folder");
                  if (picked) {
                    updateActiveSession((s) => ({ ...s, workspaceDir: picked }));
                    if (agentConn?.running) {
                      void agentApi
                        .updateConfig(agentConn, { execution: { workspace_dir: picked } })
                        .catch(() => {});
                    }
                    onWorkspaceUpdated?.(picked);
                  }
                }}
              >
                <FolderOpen size={13} />
                <span>
                  {currentWorkspace
                    ? currentWorkspace.split(/[\\/]/).filter(Boolean).pop() || currentWorkspace
                    : "No Workspace"}
                </span>
              </button>

              {!sidebarOpen && (
                <button
                  type="button"
                  className="owui-icon-btn"
                  title="New Chat"
                  onClick={() => void threadListAdapter.onSwitchToNewThread?.()}
                >
                  <MessageSquarePlus size={16} />
                </button>
              )}
            </div>

            <div className="row">
              <button
                type="button"
                className={`btn owui-compact-btn ${temporaryChat ? "primary" : ""}`}
                title="Temporary Chat (not saved to SQLite history)"
                onClick={() => {
                  if (!temporaryChat) {
                    setTempSession(
                      createBlankThread(
                        effectiveModel,
                        resolvedTarget.provider,
                        currentMode,
                        currentWorkspace,
                      ),
                    );
                    setTemporaryChat(true);
                  } else {
                    setTemporaryChat(false);
                  }
                }}
              >
                <Sparkles size={13} />
                <span>{temporaryChat ? "Temp On" : "Temp"}</span>
              </button>

              <button
                type="button"
                className="owui-icon-btn"
                title="Export chat as Markdown"
                disabled={activeSession.messages.length === 0}
                onClick={() => exportMarkdown(activeSession)}
              >
                <Download size={15} />
              </button>

              <button
                type="button"
                className="owui-icon-btn"
                title="Agent, Memory, Obsidian & MCP Settings"
                onClick={onOpenSettingsTab}
              >
                <Settings size={15} />
              </button>

              <button
                type="button"
                className={`owui-icon-btn ${controlsOpen ? "active" : ""}`}
                title="Chat Controls & Sampling Parameters"
                onClick={() => setControlsOpen((v) => !v)}
              >
                <PanelRight size={16} />
              </button>
            </div>
          </header>

          {agentConn && !agentConn.running && (
            <div className="xinfer-docker-banner warn">
              <div className="row">
                <AlertTriangle size={15} />
                <span>
                  {agentConn.error ||
                    "Host Python Agent service is not running yet. Set up the agent runtime in Settings to chat."}
                </span>
              </div>
              <button type="button" className="btn primary" onClick={onOpenSettingsTab}>
                Open Agent Setup
              </button>
            </div>
          )}

          {showDockerUnavailableBanner && (
            <div className="xinfer-docker-banner">
              <div className="row">
                <Container size={15} />
                <span>
                  {dockerErrorBanner || dockerStatus?.error || "Docker Desktop is not running."} Start Docker
                  Desktop (Recommended) for isolated execution, or run this chat in Local Mode.
                </span>
              </div>
              <div className="row">
                <button type="button" className="btn" onClick={() => void refreshDockerStatus()}>
                  Retry Docker Check
                </button>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() => {
                    updateActiveSession((s) => ({ ...s, mode: "local" }));
                    setDockerErrorBanner("");
                  }}
                >
                  Run This Chat in Local Mode
                </button>
              </div>
            </div>
          )}

          <ThreadPrimitive.Root className="owui-thread-root">
            <ThreadPrimitive.Viewport className="owui-thread">
              <ThreadPrimitive.Empty>
                <div className="owui-welcome">
                  <div className="owui-welcome-avatar">
                    <Sparkles size={24} />
                  </div>
                  <h2 className="owui-welcome-title">
                    {effectiveModel || "Select a Local Xinfer or BYOK Model"}
                  </h2>
                  <p className="owui-welcome-sub">
                    {models.length === 0 && byokModels.length === 0 ? (
                      <>
                        Register a <code>.xinfer</code> model in{" "}
                        <button type="button" className="owui-inline-link" onClick={onOpenModelsTab}>
                          Models &amp; Swap
                        </button>{" "}
                        or enable a BYOK Cloud provider in{" "}
                        <button type="button" className="owui-inline-link" onClick={onOpenSettingsTab}>
                          Settings
                        </button>
                        .
                      </>
                    ) : (
                      <>
                        Running in{" "}
                        <code>{currentMode === "container" ? "Containerized Sandbox" : "Local Mode"}</code>{" "}
                        via Microsoft Agent Framework + AG-UI with host Tier 1 Memory &amp; QMD Obsidian tools.
                      </>
                    )}
                  </p>

                  <div className="owui-starters">
                    {STARTER_PROMPTS.map((sp) => (
                      <WelcomeStarterButton
                        key={sp.title}
                        title={sp.title}
                        subtitle={sp.subtitle}
                        prompt={sp.prompt}
                        disabled={!effectiveModel || !agentConn?.running}
                      />
                    ))}
                  </div>
                </div>
              </ThreadPrimitive.Empty>

              <div className="owui-messages-column">
                <ThreadPrimitive.Messages
                  components={{
                    UserMessage: UserMessageView,
                    EditComposer: UserEditComposerView,
                    AssistantMessage,
                  }}
                />
                <InterruptApprovalBanner />
              </div>

              <ThreadPrimitive.ScrollToBottom className="owui-scroll-bottom-btn" title="Scroll to bottom">
                <ArrowDown size={15} />
              </ThreadPrimitive.ScrollToBottom>
            </ThreadPrimitive.Viewport>

            <div className="owui-composer-dock">
              <ComposerPrimitive.Root className="owui-composer-box">
                <div className="owui-composer-previews">
                  <ComposerPrimitive.Attachments
                    components={{
                      Attachment: ComposerAttachmentPill,
                    }}
                  />
                </div>

                <ComposerPrimitive.Input
                  className="owui-composer-input"
                  rows={1}
                  placeholder={
                    effectiveModel
                      ? `Message ${effectiveModel} (${currentMode === "container" ? "Containerized" : "Local"})... (Enter sends, Shift+Enter newline)`
                      : "Register or select a model to start..."
                  }
                />

                <div className="owui-composer-bar">
                  <div className="row">
                    <ComposerPrimitive.AddAttachment className="owui-tool-pill" multiple>
                      <Paperclip size={14} />
                      <span>Attach</span>
                    </ComposerPrimitive.AddAttachment>

                    <button
                      type="button"
                      className={`owui-tool-pill ${activeSession.params.thinking !== "model" ? "active" : ""}`}
                      title="Cycle model thinking mode (Model Default / Force On / Force Off)"
                      onClick={cycleThinking}
                    >
                      <Brain size={14} />
                      <span>
                        Think:{" "}
                        {activeSession.params.thinking === "model"
                          ? "Auto"
                          : activeSession.params.thinking === "on"
                            ? "On"
                            : "Off"}
                      </span>
                    </button>

                    <button
                      type="button"
                      className={`owui-tool-pill ${controlsOpen ? "active" : ""}`}
                      title="System Prompt & Generation Parameters"
                      onClick={() => setControlsOpen((v) => !v)}
                    >
                      <SlidersHorizontal size={14} />
                      <span>Params</span>
                    </button>
                  </div>

                  <ComposerInputAutoSend disabled={!effectiveModel || !agentConn?.running} />
                </div>
              </ComposerPrimitive.Root>
            </div>
          </ThreadPrimitive.Root>
        </div>

        {controlsOpen && (
          <aside className="owui-controls">
            <div className="owui-controls-header">
              <strong>Chat Controls</strong>
              <button type="button" className="owui-icon-btn" onClick={() => setControlsOpen(false)}>
                <X size={15} />
              </button>
            </div>

            <div className="owui-control-section">
              <div className="muted" style={{ fontSize: 12 }}>
                Target: <b>{resolvedTarget.provider.toUpperCase()}</b> ·{" "}
                <code>{resolvedTarget.model || "(none)"}</code>
                {resolvedTarget.provider !== "xinfer" && (
                  <div style={{ marginTop: 4 }}>
                    Xinfer-only fields (<code>enable_thinking</code>, <code>top_k</code>,{" "}
                    <code>min_p</code>) are automatically omitted for cloud providers.
                  </div>
                )}
              </div>
            </div>

            <div className="owui-control-section">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <label className="owui-control-label">System Prompt</label>
                <div className="row" style={{ gap: 4 }}>
                  {SYSTEM_PRESETS.map((p) => (
                    <button
                      key={p.label}
                      type="button"
                      className="owui-mini-chip"
                      onClick={() => updateActiveSession((s) => ({ ...s, systemPrompt: p.prompt }))}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
              <textarea
                rows={4}
                value={activeSession.systemPrompt}
                onChange={(e) =>
                  updateActiveSession((s) => ({ ...s, systemPrompt: e.target.value }))
                }
                placeholder="Set system instructions..."
              />
            </div>

            <div className="owui-control-section">
              <label className="owui-control-label">Thinking &amp; Reasoning Effort</label>
              <div className="owui-param-grid">
                <div>
                  <span className="muted">Thinking Mode</span>
                  <select
                    value={activeSession.params.thinking}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, thinking: e.target.value as ThinkingMode },
                      }))
                    }
                  >
                    <option value="model">Model Default</option>
                    <option value="on">Force On (enable_thinking: true)</option>
                    <option value="off">Force Off (enable_thinking: false)</option>
                  </select>
                </div>

                <div>
                  <span className="muted">Reasoning Effort</span>
                  <select
                    value={activeSession.params.reasoningEffort}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: {
                          ...s.params,
                          reasoningEffort: e.target.value as ChatGenerationParams["reasoningEffort"],
                        },
                      }))
                    }
                  >
                    <option value="model">Model Default</option>
                    <option value="none">none</option>
                    <option value="minimal">minimal</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                    <option value="max">max</option>
                  </select>
                </div>
              </div>
            </div>

            <div className="owui-control-section">
              <div className="row" style={{ justifyContent: "space-between" }}>
                <label className="owui-control-label">Sampling Parameters</label>
                <label className="row" style={{ gap: 6, fontSize: 12, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={activeSession.params.useCustomSampling}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, useCustomSampling: e.target.checked },
                      }))
                    }
                  />
                  <span>Override defaults</span>
                </label>
              </div>

              <div
                className={`owui-param-grid ${
                  !activeSession.params.useCustomSampling ? "owui-dimmed" : ""
                }`}
              >
                <div className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="muted">Temperature</span>
                    <b>{activeSession.params.temperature.toFixed(2)}</b>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.temperature}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, temperature: Number(e.target.value) },
                      }))
                    }
                  />
                </div>

                <div className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="muted">Top P</span>
                    <b>{activeSession.params.topP.toFixed(2)}</b>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.topP}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, topP: Number(e.target.value) },
                      }))
                    }
                  />
                </div>

                <div className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="muted">Top K</span>
                    <b>{activeSession.params.topK}</b>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={200}
                    step={1}
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.topK}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, topK: Number(e.target.value) },
                      }))
                    }
                  />
                </div>

                <div className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span className="muted">Min P</span>
                    <b>{activeSession.params.minP.toFixed(2)}</b>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.5}
                    step={0.01}
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.minP}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, minP: Number(e.target.value) },
                      }))
                    }
                  />
                </div>

                <div>
                  <span className="muted">Max Tokens</span>
                  <input
                    type="number"
                    min={64}
                    max={32768}
                    step={128}
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.maxTokens}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, maxTokens: Number(e.target.value) || 4096 },
                      }))
                    }
                  />
                </div>

                <div>
                  <span className="muted">Seed (optional)</span>
                  <input
                    type="text"
                    disabled={!activeSession.params.useCustomSampling}
                    value={activeSession.params.seed}
                    placeholder="Random"
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, seed: e.target.value },
                      }))
                    }
                  />
                </div>
              </div>
            </div>
          </aside>
        )}

        {artifactPreview && (
          <aside className="owui-artifact-drawer">
            <div className="owui-controls-header">
              <strong>Live Preview ({artifactPreview.lang.toUpperCase()})</strong>
              <button
                type="button"
                className="owui-icon-btn"
                onClick={() => setArtifactPreview(null)}
              >
                <X size={15} />
              </button>
            </div>
            <iframe
              title="Xinfer Artifact Preview"
              className="owui-artifact-frame"
              sandbox="allow-scripts"
              srcDoc={artifactPreview.code}
            />
          </aside>
        )}
      </div>
    </AssistantRuntimeProvider>
  );
}
