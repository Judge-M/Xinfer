import { useEffect, useMemo, useRef, useState, ClipboardEvent, DragEvent } from "react";
import {
  ArrowDown,
  ArrowUp,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  FileText,
  ImagePlus,
  MessageSquare,
  MessageSquarePlus,
  PanelLeft,
  PanelRight,
  Pencil,
  Pin,
  PinOff,
  RefreshCw,
  Search,
  SlidersHorizontal,
  Sparkles,
  Square,
  ThumbsDown,
  ThumbsUp,
  Trash2,
  X,
  Zap,
} from "lucide-react";
import { MarkdownRenderer, PreviewArtifact } from "./MarkdownRenderer";
import type {
  ChatFileAttachment,
  ChatGenerationParams,
  ChatImageAttachment,
  ChatMessage,
  ChatSession,
  ChatTimings,
  SwapModel,
  SwapStatus,
  ThinkingMode,
} from "../types";

interface ChatPlaygroundProps {
  swapUrl: string;
  models: SwapModel[];
  status: SwapStatus | null;
  selectedModel: string;
  onSelectModel: (modelId: string) => void;
  onOpenModelsTab: () => void;
}

const STORAGE_KEY = "xinfer.chats.v1";

const DEFAULT_SYSTEM_PROMPT = "You are a helpful local AI assistant.";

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

const SYSTEM_PRESETS: Array<{ label: string; prompt: string }> = [
  { label: "Default", prompt: DEFAULT_SYSTEM_PROMPT },
  {
    label: "Coder",
    prompt:
      "You are an expert systems and application developer. Write clean, accurate, idiomatic code with concise explanations.",
  },
  {
    label: "Concise",
    prompt: "Answer directly, accurately, and concisely. Skip filler and keep formatting clean.",
  },
  {
    label: "Analyst",
    prompt:
      "Think systematically step by step, verify edge cases and numbers, and present a structured conclusion.",
  },
];

const STARTER_PROMPTS = [
  {
    title: "Explain Architecture",
    subtitle: "How DirectStorage 1.4.0 & NVFP4 KV cache boost Blackwell",
    prompt:
      "Explain in 4 concise bullet points how DirectStorage 1.4.0 GPU Zstd streaming and NVFP4 KV cache reduce VRAM pressure on NVIDIA Blackwell GPUs.",
  },
  {
    title: "Write Code",
    subtitle: "Clean async TypeScript or C++20 implementation",
    prompt:
      "Write a clean, well-typed async queue worker pool in TypeScript with bounded concurrency, cancellation via AbortSignal, and a usage example.",
  },
  {
    title: "Debug & Review",
    subtitle: "Spot subtle race conditions or memory issues",
    prompt:
      "Review common pitfalls when cancelling streaming SSE fetch calls in React 19 hooks and show the cleanest pattern using AbortController.",
  },
  {
    title: "Vision Analysis",
    subtitle: "Paste (Ctrl+V) or drop an image to inspect it",
    prompt: "Describe what you see in the attached image concisely and list key details.",
  },
];

const uid = (): string => `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`;

function createBlankSession(modelId: string, systemPrompt = DEFAULT_SYSTEM_PROMPT): ChatSession {
  const now = Date.now();
  return {
    id: uid(),
    title: "New Chat",
    pinned: false,
    createdAt: now,
    updatedAt: now,
    modelId,
    systemPrompt,
    params: { ...DEFAULT_PARAMS },
    messages: [],
  };
}

function loadSavedSessions(fallbackModel: string): ChatSession[] {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return [createBlankSession(fallbackModel)];
    const parsed = JSON.parse(raw);
    if (Array.isArray(parsed) && parsed.length > 0) {
      return parsed.map((s) => ({
        ...createBlankSession(fallbackModel),
        ...s,
        params: { ...DEFAULT_PARAMS, ...(s.params ?? {}) },
        messages: Array.isArray(s.messages) ? s.messages : [],
      }));
    }
  } catch {
    // Ignore corrupt storage
  }
  return [createBlankSession(fallbackModel)];
}

function groupByDate(sessions: ChatSession[]) {
  const pinned: ChatSession[] = [];
  const today: ChatSession[] = [];
  const yesterday: ChatSession[] = [];
  const week: ChatSession[] = [];
  const older: ChatSession[] = [];

  const startToday = new Date();
  startToday.setHours(0, 0, 0, 0);
  const todayMs = startToday.getTime();
  const yesterdayMs = todayMs - 86_400_000;
  const weekMs = todayMs - 7 * 86_400_000;

  const sorted = [...sessions].sort((a, b) => b.updatedAt - a.updatedAt);
  for (const s of sorted) {
    if (s.pinned) {
      pinned.push(s);
    } else if (s.updatedAt >= todayMs) {
      today.push(s);
    } else if (s.updatedAt >= yesterdayMs) {
      yesterday.push(s);
    } else if (s.updatedAt >= weekMs) {
      week.push(s);
    } else {
      older.push(s);
    }
  }

  return [
    { label: "Pinned", items: pinned },
    { label: "Today", items: today },
    { label: "Yesterday", items: yesterday },
    { label: "Previous 7 Days", items: week },
    { label: "Older", items: older },
  ].filter((g) => g.items.length > 0);
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Failed reading image"));
    reader.readAsDataURL(file);
  });
}

function readFileAsText(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result ?? ""));
    reader.onerror = () => reject(reader.error ?? new Error("Failed reading file"));
    reader.readAsText(file);
  });
}

function formatDuration(ms?: number): string {
  if (!ms || ms <= 0) return "";
  if (ms < 1000) return `${Math.round(ms)}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

function buildApiUserContent(msg: ChatMessage) {
  let combinedText = msg.content;
  if (msg.files && msg.files.length > 0) {
    const fileContext = msg.files
      .map((f) => `[Attached file: ${f.name}]\n\`\`\`\n${f.content}\n\`\`\``)
      .join("\n\n");
    combinedText = combinedText ? `${fileContext}\n\n${combinedText}` : fileContext;
  }
  if (!msg.images || msg.images.length === 0) {
    return combinedText;
  }
  const parts: Array<{ type: string; text?: string; image_url?: { url: string } }> = [];
  for (const img of msg.images) {
    parts.push({ type: "image_url", image_url: { url: img.dataUrl } });
  }
  if (combinedText) {
    parts.push({ type: "text", text: combinedText });
  }
  return parts;
}

export function ChatPlayground({
  swapUrl,
  models,
  status,
  selectedModel,
  onSelectModel,
  onOpenModelsTab,
}: ChatPlaygroundProps) {
  const [sessions, setSessions] = useState<ChatSession[]>(() => loadSavedSessions(selectedModel));
  const [activeId, setActiveId] = useState<string>(() => {
    const loaded = loadSavedSessions(selectedModel);
    return loaded[0].id;
  });
  const [temporaryChat, setTemporaryChat] = useState(false);
  const [tempSession, setTempSession] = useState<ChatSession>(() => createBlankSession(selectedModel));

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [controlsOpen, setControlsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameValue, setRenameValue] = useState("");

  // Composer state
  const [inputText, setInputText] = useState("");
  const [attachedImages, setAttachedImages] = useState<ChatImageAttachment[]>([]);
  const [attachedFiles, setAttachedFiles] = useState<ChatFileAttachment[]>([]);
  const [dragOver, setDragOver] = useState(false);

  // Streaming & message UI state
  const [streaming, setStreaming] = useState(false);
  const [copiedId, setCopiedId] = useState<string>("");
  const [expandedThink, setExpandedThink] = useState<Record<string, boolean>>({});
  const [editingMsgIdx, setEditingMsgIdx] = useState<number | null>(null);
  const [editingMsgText, setEditingMsgText] = useState("");
  const [showScrollBottom, setShowScrollBottom] = useState(false);
  const [artifactPreview, setArtifactPreview] = useState<PreviewArtifact | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const scrollContainerRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const imageInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const activeSession = useMemo(() => {
    if (temporaryChat) return tempSession;
    return sessions.find((s) => s.id === activeId) ?? sessions[0];
  }, [temporaryChat, tempSession, sessions, activeId]);

  const effectiveModel = selectedModel || activeSession?.modelId || models[0]?.id || "";

  // Persist non-temporary sessions cleanly
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions.slice(0, 80)));
    } catch {
      // Ignore quota errors
    }
  }, [sessions]);

  // Keep activeSession.modelId synced if user picks from top selector
  useEffect(() => {
    if (selectedModel && activeSession && activeSession.modelId !== selectedModel) {
      updateActiveSession((s) => ({ ...s, modelId: selectedModel }));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedModel]);

  // Auto-grow textarea like Open WebUI composer
  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 220)}px`;
  }, [inputText]);

  const scrollToBottom = (smooth = true) => {
    messagesEndRef.current?.scrollIntoView({ behavior: smooth ? "smooth" : "auto" });
  };

  useEffect(() => {
    if (!showScrollBottom) {
      scrollToBottom(false);
    }
  }, [activeSession?.messages.length, streaming, showScrollBottom]);

  const handleScroll = () => {
    const el = scrollContainerRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    setShowScrollBottom(distanceFromBottom > 120);
  };

  const updateActiveSession = (updater: (prev: ChatSession) => ChatSession) => {
    if (temporaryChat) {
      setTempSession((prev) => updater(prev));
      return;
    }
    setSessions((prev) => prev.map((s) => (s.id === activeSession.id ? updater(s) : s)));
  };

  const handleNewChat = () => {
    if (streaming) stopGeneration();
    setEditingMsgIdx(null);
    setAttachedImages([]);
    setAttachedFiles([]);
    if (temporaryChat) {
      setTempSession(createBlankSession(effectiveModel));
      return;
    }
    const created = createBlankSession(effectiveModel);
    setSessions((prev) => [created, ...prev]);
    setActiveId(created.id);
  };

  const toggleTemporaryChat = () => {
    if (streaming) stopGeneration();
    if (!temporaryChat) {
      setTempSession(createBlankSession(effectiveModel));
      setTemporaryChat(true);
    } else {
      setTemporaryChat(false);
    }
  };

  const deleteSession = (id: string) => {
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== id);
      if (remaining.length === 0) {
        const fresh = createBlankSession(effectiveModel);
        setActiveId(fresh.id);
        return [fresh];
      }
      if (id === activeId) {
        setActiveId(remaining[0].id);
      }
      return remaining;
    });
  };

  const togglePinSession = (id: string) => {
    setSessions((prev) => prev.map((s) => (s.id === id ? { ...s, pinned: !s.pinned } : s)));
  };

  const commitRename = (id: string) => {
    const clean = renameValue.trim();
    if (clean) {
      setSessions((prev) => prev.map((s) => (s.id === id ? { ...s, title: clean } : s)));
    }
    setRenamingId(null);
  };

  const filteredGroups = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const matched = q
      ? sessions.filter(
          (s) =>
            s.title.toLowerCase().includes(q) ||
            s.messages.some((m) => m.content.toLowerCase().includes(q)),
        )
      : sessions;
    return groupByDate(matched);
  }, [sessions, searchQuery]);

  const stopGeneration = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setStreaming(false);
  };

  const addPickedFiles = async (fileList: FileList | File[]) => {
    for (const file of Array.from(fileList)) {
      if (file.type.startsWith("image/")) {
        const dataUrl = await readFileAsDataUrl(file);
        setAttachedImages((prev) => [
          ...prev,
          { id: uid(), name: file.name || "pasted-image.png", mimeType: file.type, dataUrl },
        ]);
      } else {
        if (file.size > 512 * 1024) {
          // Guard huge binary uploads cleanly
          continue;
        }
        const content = await readFileAsText(file);
        setAttachedFiles((prev) => [...prev, { id: uid(), name: file.name, size: file.size, content }]);
      }
    }
  };

  const handlePaste = (e: ClipboardEvent<HTMLTextAreaElement>) => {
    const items = e.clipboardData?.items;
    if (!items) return;
    const files: File[] = [];
    for (const item of Array.from(items)) {
      if (item.kind === "file") {
        const f = item.getAsFile();
        if (f) files.push(f);
      }
    }
    if (files.length > 0) {
      e.preventDefault();
      void addPickedFiles(files);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragOver(false);
    if (e.dataTransfer?.files?.length) {
      void addPickedFiles(e.dataTransfer.files);
    }
  };

  const runCompletion = async (historyBeforeAssistant: ChatMessage[]) => {
    if (!effectiveModel) return;
    const controller = new AbortController();
    abortRef.current = controller;
    setStreaming(true);

    const assistantMsgId = uid();
    const params = activeSession.params;
    const startedAt = performance.now();
    let thinkingStart: number | null = null;
    let thinkingDurationMs = 0;

    const baseAssistant: ChatMessage = {
      id: assistantMsgId,
      role: "assistant",
      content: "",
      reasoning: "",
      model: effectiveModel,
      createdAt: Date.now(),
    };

    const sessionIdAtStart = activeSession.id;
    const patchSessionMessages = (msgs: ChatMessage[], maybeTitle?: string) => {
      if (temporaryChat) {
        setTempSession((prev) => ({
          ...prev,
          title: maybeTitle ?? prev.title,
          updatedAt: Date.now(),
          messages: msgs,
        }));
      } else {
        setSessions((prev) =>
          prev.map((s) =>
            s.id === sessionIdAtStart
              ? { ...s, title: maybeTitle ?? s.title, updatedAt: Date.now(), messages: msgs }
              : s,
          ),
        );
      }
    };

    const firstUserText = historyBeforeAssistant.find((m) => m.role === "user")?.content?.trim() ?? "";
    const autoTitle =
      activeSession.title === "New Chat" && firstUserText
        ? firstUserText.slice(0, 48) + (firstUserText.length > 48 ? "..." : "")
        : undefined;

    patchSessionMessages([...historyBeforeAssistant, baseAssistant], autoTitle);

    try {
      const apiMsgs = [
        ...(activeSession.systemPrompt.trim()
          ? [{ role: "system", content: activeSession.systemPrompt.trim() }]
          : []),
        ...historyBeforeAssistant.map((m) => ({
          role: m.role,
          content: m.role === "user" ? buildApiUserContent(m) : m.content,
        })),
      ];

      const body: Record<string, unknown> = {
        model: effectiveModel,
        messages: apiMsgs,
        stream: true,
        timings_per_token: true,
        stream_options: { include_usage: true },
      };

      if (params.thinking === "on") body.enable_thinking = true;
      else if (params.thinking === "off") body.enable_thinking = false;

      if (params.reasoningEffort !== "model") {
        body.reasoning_effort = params.reasoningEffort;
      }

      if (params.useCustomSampling) {
        body.temperature = params.temperature;
        body.top_p = params.topP;
        body.top_k = params.topK;
        body.min_p = params.minP;
        body.max_tokens = params.maxTokens;
        const parsedSeed = Number.parseInt(params.seed.trim(), 10);
        if (Number.isFinite(parsedSeed) && parsedSeed >= 0) {
          body.seed = parsedSeed;
        }
      }

      const res = await fetch(`${swapUrl}/v1/chat/completions`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: controller.signal,
      });

      if (!res.ok || !res.body) {
        throw new Error(await res.text());
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buf = "";
      let content = "";
      let reasoning = "";
      let latestTimings: ChatTimings | undefined;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += decoder.decode(value, { stream: true });
        const lines = buf.split("\n");
        buf = lines.pop() ?? "";
        for (const raw of lines) {
          const line = raw.trim();
          if (!line.startsWith("data:")) continue;
          const payload = line.slice(5).trim();
          if (payload === "[DONE]") continue;
          try {
            const parsed = JSON.parse(payload);
            const delta = parsed.choices?.[0]?.delta;
            if (delta?.reasoning_content) {
              if (thinkingStart === null) thinkingStart = performance.now();
              reasoning += delta.reasoning_content;
              thinkingDurationMs = performance.now() - thinkingStart;
            }
            if (delta?.content) {
              if (thinkingStart !== null && thinkingDurationMs === 0) {
                thinkingDurationMs = performance.now() - thinkingStart;
              }
              content += delta.content;
            }
            if (parsed.timings || parsed.usage) {
              latestTimings = {
                promptTokens: parsed.usage?.prompt_tokens ?? parsed.timings?.prompt_n,
                cachedTokens: parsed.timings?.cache_n,
                completionTokens: parsed.usage?.completion_tokens ?? parsed.timings?.predicted_n,
                promptPerSecond: parsed.timings?.prompt_per_second,
                decodePerSecond: parsed.timings?.predicted_per_second,
                draftTokens: parsed.timings?.draft_n,
                acceptedTokens: parsed.timings?.draft_n_accepted,
                elapsedMs: performance.now() - startedAt,
              };
            }
            patchSessionMessages([
              ...historyBeforeAssistant,
              {
                ...baseAssistant,
                content,
                reasoning,
                thinkingDurationMs: thinkingDurationMs || undefined,
                timings: latestTimings,
              },
            ]);
          } catch {
            // Skip keepalive comments
          }
        }
      }
    } catch (err) {
      if ((err as { name?: string })?.name !== "AbortError") {
        patchSessionMessages([
          ...historyBeforeAssistant,
          {
            ...baseAssistant,
            content: `Error: ${String(err)}`,
            error: true,
          },
        ]);
      }
    } finally {
      abortRef.current = null;
      setStreaming(false);
    }
  };

  const handleSend = (overridePrompt?: string) => {
    const prompt = (overridePrompt ?? inputText).trim();
    if ((!prompt && attachedImages.length === 0 && attachedFiles.length === 0) || !effectiveModel || streaming) {
      return;
    }
    const userMsg: ChatMessage = {
      id: uid(),
      role: "user",
      content: prompt,
      images: attachedImages.length > 0 ? attachedImages : undefined,
      files: attachedFiles.length > 0 ? attachedFiles : undefined,
      createdAt: Date.now(),
    };
    const nextHistory = [...activeSession.messages, userMsg];
    if (!overridePrompt) setInputText("");
    setAttachedImages([]);
    setAttachedFiles([]);
    setShowScrollBottom(false);
    void runCompletion(nextHistory);
  };

  const handleRegenerate = (assistantIdx: number) => {
    if (streaming) return;
    // Slice history up to the user message preceding assistantIdx
    const prefix = activeSession.messages.slice(0, assistantIdx);
    if (prefix.length === 0) return;
    void runCompletion(prefix);
  };

  const handleSaveEditedMessage = (idx: number, resendIfUser: boolean) => {
    const clean = editingMsgText.trim();
    setEditingMsgIdx(null);
    if (!clean) return;
    if (resendIfUser) {
      const target = activeSession.messages[idx];
      const prefix = [...activeSession.messages.slice(0, idx), { ...target, content: clean }];
      void runCompletion(prefix);
    } else {
      updateActiveSession((s) => ({
        ...s,
        updatedAt: Date.now(),
        messages: s.messages.map((m, mi) => (mi === idx ? { ...m, content: clean } : m)),
      }));
    }
  };

  const deleteMessage = (idx: number) => {
    if (streaming) return;
    updateActiveSession((s) => ({
      ...s,
      messages: s.messages.filter((_, mi) => mi !== idx),
    }));
  };

  const rateMessage = (idx: number, rating: "up" | "down") => {
    updateActiveSession((s) => ({
      ...s,
      messages: s.messages.map((m, mi) =>
        mi === idx ? { ...m, rating: m.rating === rating ? null : rating } : m,
      ),
    }));
  };

  const copyMessage = (key: string, text: string) => {
    void navigator.clipboard.writeText(text);
    setCopiedId(key);
    window.setTimeout(() => setCopiedId(""), 1400);
  };

  const exportMarkdown = (session: ChatSession) => {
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

  const activeSwapModel = models.find((m) => m.id === effectiveModel);

  return (
    <div
      className={`owui-shell ${dragOver ? "drag-over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={handleDrop}
    >
      {/* Left Conversations Sidebar (Open WebUI-style) */}
      {sidebarOpen && (
        <aside className="owui-sidebar">
          <div className="owui-sidebar-top">
            <button type="button" className="btn primary owui-new-chat-btn" onClick={handleNewChat}>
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
                        if (streaming) stopGeneration();
                        setTemporaryChat(false);
                        setActiveId(s.id);
                        if (s.modelId && models.some((m) => m.id === s.modelId)) {
                          onSelectModel(s.modelId);
                        }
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
                            <button type="button" title="Delete" onClick={() => deleteSession(s.id)}>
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

      {/* Center Stage */}
      <div className="owui-main">
        {/* Top Bar */}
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
                  activeSwapModel?.loaded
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
                {models.length === 0 && <option value="">No registered models</option>}
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id}
                    {m.loaded ? " · Active" : ""}
                    {m.uncensored ? " · Uncensored" : ""}
                  </option>
                ))}
              </select>
            </div>

            {!sidebarOpen && (
              <button type="button" className="owui-icon-btn" title="New Chat" onClick={handleNewChat}>
                <MessageSquarePlus size={16} />
              </button>
            )}
          </div>

          <div className="row">
            <button
              type="button"
              className={`btn owui-compact-btn ${temporaryChat ? "primary" : ""}`}
              title="Temporary Chat (not saved to local history)"
              onClick={toggleTemporaryChat}
            >
              <Sparkles size={13} />
              <span>{temporaryChat ? "Temp Chat On" : "Temp"}</span>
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
              className={`owui-icon-btn ${controlsOpen ? "active" : ""}`}
              title="Chat Controls & Sampling Parameters"
              onClick={() => setControlsOpen((v) => !v)}
            >
              <PanelRight size={16} />
            </button>
          </div>
        </header>

        {/* Scrollable Message Thread */}
        <div className="owui-thread" ref={scrollContainerRef} onScroll={handleScroll}>
          {activeSession.messages.length === 0 ? (
            <div className="owui-welcome">
              <div className="owui-welcome-avatar">
                <Sparkles size={24} />
              </div>
              <h2 className="owui-welcome-title">
                {effectiveModel || "Select a local Blackwell model"}
              </h2>
              <p className="owui-welcome-sub">
                {models.length === 0 ? (
                  <>
                    Register or 1-Click Install a Ready <code>.xinfer</code> model in{" "}
                    <button type="button" className="owui-inline-link" onClick={onOpenModelsTab}>
                      Models &amp; Swap
                    </button>{" "}
                    to start chatting.
                  </>
                ) : activeSwapModel?.loaded ? (
                  <>
                    Loaded in VRAM and ready. Context reuse &amp; DirectStorage 1.4.0 active via{" "}
                    <code>xinfer-swap</code>.
                  </>
                ) : (
                  <>
                    Ready to auto-load via <code>xinfer-swap</code> on your first message.
                  </>
                )}
              </p>

              <div className="owui-starters">
                {STARTER_PROMPTS.map((sp) => (
                  <button
                    key={sp.title}
                    type="button"
                    className="owui-starter-card"
                    disabled={!effectiveModel}
                    onClick={() => handleSend(sp.prompt)}
                  >
                    <div className="owui-starter-title">{sp.title}</div>
                    <div className="owui-starter-sub">{sp.subtitle}</div>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="owui-messages-column">
              {activeSession.messages.map((m, idx) => {
                const msgKey = m.id ?? `m-${idx}`;
                const isLastAssistant =
                  m.role === "assistant" && idx === activeSession.messages.length - 1;
                const isThinkingNow = isLastAssistant && streaming && Boolean(m.reasoning) && !m.content;
                const thinkOpen = expandedThink[msgKey] ?? isThinkingNow;
                const isEditing = editingMsgIdx === idx;

                if (m.role === "user") {
                  return (
                    <div key={msgKey} className="owui-turn owui-turn-user">
                      {isEditing ? (
                        <div className="owui-edit-box">
                          <textarea
                            rows={3}
                            value={editingMsgText}
                            onChange={(e) => setEditingMsgText(e.target.value)}
                          />
                          <div className="row" style={{ justifyContent: "flex-end", marginTop: 8 }}>
                            <button type="button" className="btn" onClick={() => setEditingMsgIdx(null)}>
                              Cancel
                            </button>
                            <button
                              type="button"
                              className="btn primary"
                              onClick={() => handleSaveEditedMessage(idx, true)}
                            >
                              Save &amp; Resend
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className="owui-user-wrap">
                          {m.images && m.images.length > 0 && (
                            <div className="owui-msg-images">
                              {m.images.map((img) => (
                                <img
                                  key={img.id}
                                  src={img.dataUrl}
                                  alt={img.name}
                                  className="owui-msg-img-thumb"
                                />
                              ))}
                            </div>
                          )}
                          {m.files && m.files.length > 0 && (
                            <div className="owui-msg-files">
                              {m.files.map((f) => (
                                <span key={f.id} className="owui-file-chip">
                                  <FileText size={12} /> {f.name}
                                </span>
                              ))}
                            </div>
                          )}
                          {m.content && <div className="owui-user-pill">{m.content}</div>}
                          <div className="owui-msg-actions owui-msg-actions-right">
                            <button
                              type="button"
                              title="Edit & Resend"
                              onClick={() => {
                                setEditingMsgIdx(idx);
                                setEditingMsgText(m.content);
                              }}
                            >
                              <Pencil size={13} />
                            </button>
                            <button
                              type="button"
                              title="Copy"
                              onClick={() => copyMessage(msgKey, m.content)}
                            >
                              {copiedId === msgKey ? <Check size={13} /> : <Copy size={13} />}
                            </button>
                            <button type="button" title="Delete" onClick={() => deleteMessage(idx)}>
                              <Trash2 size={13} />
                            </button>
                          </div>
                        </div>
                      )}
                    </div>
                  );
                }

                return (
                  <div key={msgKey} className="owui-turn owui-turn-assistant">
                    <div className="owui-assistant-avatar">
                      <Zap size={15} />
                    </div>
                    <div className="owui-assistant-body">
                      <div className="owui-assistant-meta">
                        <strong>{m.model || effectiveModel || "Xinfer"}</strong>
                        {m.createdAt && (
                          <span className="muted">
                            {new Date(m.createdAt).toLocaleTimeString([], {
                              hour: "2-digit",
                              minute: "2-digit",
                            })}
                          </span>
                        )}
                      </div>

                      {m.reasoning && (
                        <div className="owui-thinking">
                          <button
                            type="button"
                            className="owui-thinking-toggle"
                            onClick={() =>
                              setExpandedThink((prev) => ({ ...prev, [msgKey]: !thinkOpen }))
                            }
                          >
                            <Brain size={14} />
                            <span>
                              {isThinkingNow
                                ? `Thinking${m.thinkingDurationMs ? ` (${formatDuration(m.thinkingDurationMs)})` : "..."}`
                                : `Thought${m.thinkingDurationMs ? ` for ${formatDuration(m.thinkingDurationMs)}` : " process"}`}
                            </span>
                            {thinkOpen ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
                          </button>
                          {thinkOpen && <div className="owui-thinking-content">{m.reasoning}</div>}
                        </div>
                      )}

                      {isEditing ? (
                        <div className="owui-edit-box">
                          <textarea
                            rows={5}
                            value={editingMsgText}
                            onChange={(e) => setEditingMsgText(e.target.value)}
                          />
                          <div className="row" style={{ justifyContent: "flex-end", marginTop: 8 }}>
                            <button type="button" className="btn" onClick={() => setEditingMsgIdx(null)}>
                              Cancel
                            </button>
                            <button
                              type="button"
                              className="btn primary"
                              onClick={() => handleSaveEditedMessage(idx, false)}
                            >
                              Save
                            </button>
                          </div>
                        </div>
                      ) : (
                        <div className={m.error ? "owui-error-text" : ""}>
                          <MarkdownRenderer
                            content={m.content}
                            streaming={isLastAssistant && streaming}
                            onPreviewArtifact={setArtifactPreview}
                          />
                        </div>
                      )}

                      {!isEditing && (
                        <div className="owui-assistant-footer">
                          <div className="owui-msg-actions">
                            <button
                              type="button"
                              title="Copy response"
                              onClick={() => copyMessage(msgKey, m.content)}
                            >
                              {copiedId === msgKey ? <Check size={13} /> : <Copy size={13} />}
                            </button>
                            <button
                              type="button"
                              title="Edit message"
                              onClick={() => {
                                setEditingMsgIdx(idx);
                                setEditingMsgText(m.content);
                              }}
                            >
                              <Pencil size={13} />
                            </button>
                            <button
                              type="button"
                              title="Regenerate response"
                              disabled={streaming}
                              onClick={() => handleRegenerate(idx)}
                            >
                              <RefreshCw size={13} />
                            </button>
                            <button
                              type="button"
                              title="Good response"
                              className={m.rating === "up" ? "rated-up" : ""}
                              onClick={() => rateMessage(idx, "up")}
                            >
                              <ThumbsUp size={13} />
                            </button>
                            <button
                              type="button"
                              title="Poor response"
                              className={m.rating === "down" ? "rated-down" : ""}
                              onClick={() => rateMessage(idx, "down")}
                            >
                              <ThumbsDown size={13} />
                            </button>
                            <button
                              type="button"
                              title="Delete message"
                              disabled={streaming}
                              onClick={() => deleteMessage(idx)}
                            >
                              <Trash2 size={13} />
                            </button>
                          </div>

                          {m.timings && (m.timings.decodePerSecond || m.timings.completionTokens) && (
                            <div className="owui-timings-pill">
                              {m.timings.decodePerSecond ? (
                                <span>{m.timings.decodePerSecond.toFixed(1)} tok/s</span>
                              ) : null}
                              {m.timings.completionTokens ? (
                                <span>{m.timings.completionTokens} tok</span>
                              ) : null}
                              {m.timings.cachedTokens ? (
                                <span>{m.timings.cachedTokens} cached</span>
                              ) : null}
                              {m.timings.draftTokens ? (
                                <span>
                                  MTP{" "}
                                  {Math.round(
                                    ((m.timings.acceptedTokens ?? 0) / m.timings.draftTokens) * 100,
                                  )}
                                  %
                                </span>
                              ) : null}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
              <div ref={messagesEndRef} />
            </div>
          )}

          {showScrollBottom && activeSession.messages.length > 0 && (
            <button
              type="button"
              className="owui-scroll-btn"
              title="Scroll to latest"
              onClick={() => {
                setShowScrollBottom(false);
                scrollToBottom(true);
              }}
            >
              <ArrowDown size={15} />
            </button>
          )}
        </div>

        {/* Bottom Floating Pill Composer */}
        <div className="owui-composer-dock">
          <div className="owui-composer">
            {(attachedImages.length > 0 || attachedFiles.length > 0) && (
              <div className="owui-attach-tray">
                {attachedImages.map((img) => (
                  <div key={img.id} className="owui-attach-img-wrap">
                    <img src={img.dataUrl} alt={img.name} className="owui-attach-img" />
                    <button
                      type="button"
                      className="owui-attach-remove"
                      onClick={() =>
                        setAttachedImages((prev) => prev.filter((item) => item.id !== img.id))
                      }
                    >
                      <X size={11} />
                    </button>
                  </div>
                ))}
                {attachedFiles.map((f) => (
                  <div key={f.id} className="owui-file-chip">
                    <FileText size={12} />
                    <span>{f.name}</span>
                    <button
                      type="button"
                      className="owui-chip-x"
                      onClick={() =>
                        setAttachedFiles((prev) => prev.filter((item) => item.id !== f.id))
                      }
                    >
                      <X size={11} />
                    </button>
                  </div>
                ))}
              </div>
            )}

            <textarea
              ref={textareaRef}
              rows={1}
              className="owui-textarea"
              placeholder={
                effectiveModel
                  ? `Message ${effectiveModel}... (Shift+Enter for newline, paste or drop images)`
                  : "Register or select a model above first..."
              }
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              onPaste={handlePaste}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
            />

            <div className="owui-composer-bar">
              <div className="row">
                <input
                  ref={imageInputRef}
                  type="file"
                  accept="image/*"
                  multiple
                  hidden
                  onChange={(e) => {
                    if (e.target.files) void addPickedFiles(e.target.files);
                    e.target.value = "";
                  }}
                />
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".txt,.md,.json,.py,.ts,.tsx,.js,.cpp,.c,.h,.cu,.rs,.toml,.yaml,.yml,.csv,.log"
                  multiple
                  hidden
                  onChange={(e) => {
                    if (e.target.files) void addPickedFiles(e.target.files);
                    e.target.value = "";
                  }}
                />

                <button
                  type="button"
                  className="owui-tool-pill"
                  title="Attach Image (for --vision models)"
                  onClick={() => imageInputRef.current?.click()}
                >
                  <ImagePlus size={14} />
                  <span>Image</span>
                </button>

                <button
                  type="button"
                  className="owui-tool-pill"
                  title="Attach Text / Code File"
                  onClick={() => fileInputRef.current?.click()}
                >
                  <FileText size={14} />
                  <span>File</span>
                </button>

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

              <div className="row">
                {streaming ? (
                  <button
                    type="button"
                    className="owui-send-btn stop"
                    title="Stop generation"
                    onClick={stopGeneration}
                  >
                    <Square size={14} />
                  </button>
                ) : (
                  <button
                    type="button"
                    className="owui-send-btn"
                    title="Send message"
                    disabled={
                      !effectiveModel ||
                      (!inputText.trim() &&
                        attachedImages.length === 0 &&
                        attachedFiles.length === 0)
                    }
                    onClick={() => handleSend()}
                  >
                    <ArrowUp size={16} />
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Right Chat Controls Drawer (Open WebUI-style) */}
      {controlsOpen && (
        <aside className="owui-controls">
          <div className="owui-controls-header">
            <strong>Chat Controls</strong>
            <button type="button" className="owui-icon-btn" onClick={() => setControlsOpen(false)}>
              <X size={15} />
            </button>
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
                  <option value="on">Force On</option>
                  <option value="off">Force Off</option>
                </select>
              </div>
              <div>
                <span className="muted">Effort</span>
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
            <label className="row" style={{ justifyContent: "space-between", cursor: "pointer" }}>
              <span className="owui-control-label">Override Sampling Params</span>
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
            </label>

            {activeSession.params.useCustomSampling ? (
              <div className="owui-sliders">
                <label className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span>Temperature</span>
                    <code>{activeSession.params.temperature.toFixed(2)}</code>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={2}
                    step={0.05}
                    value={activeSession.params.temperature}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, temperature: Number(e.target.value) },
                      }))
                    }
                  />
                </label>

                <label className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span>Top P</span>
                    <code>{activeSession.params.topP.toFixed(2)}</code>
                  </div>
                  <input
                    type="range"
                    min={0.05}
                    max={1}
                    step={0.05}
                    value={activeSession.params.topP}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, topP: Number(e.target.value) },
                      }))
                    }
                  />
                </label>

                <label className="owui-slider-row">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <span>Min P</span>
                    <code>{activeSession.params.minP.toFixed(2)}</code>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={0.5}
                    step={0.01}
                    value={activeSession.params.minP}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, minP: Number(e.target.value) },
                      }))
                    }
                  />
                </label>

                <div className="owui-param-grid">
                  <label>
                    <span className="muted">Top K</span>
                    <input
                      type="number"
                      min={1}
                      max={200}
                      value={activeSession.params.topK}
                      onChange={(e) =>
                        updateActiveSession((s) => ({
                          ...s,
                          params: { ...s.params, topK: Number(e.target.value) || 1 },
                        }))
                      }
                    />
                  </label>
                  <label>
                    <span className="muted">Max Tokens</span>
                    <input
                      type="number"
                      min={64}
                      max={65536}
                      step={256}
                      value={activeSession.params.maxTokens}
                      onChange={(e) =>
                        updateActiveSession((s) => ({
                          ...s,
                          params: { ...s.params, maxTokens: Number(e.target.value) || 1024 },
                        }))
                      }
                    />
                  </label>
                </div>

                <label>
                  <span className="muted">Seed (optional)</span>
                  <input
                    placeholder="Random"
                    value={activeSession.params.seed}
                    onChange={(e) =>
                      updateActiveSession((s) => ({
                        ...s,
                        params: { ...s.params, seed: e.target.value },
                      }))
                    }
                  />
                </label>

                <button
                  type="button"
                  className="btn"
                  onClick={() =>
                    updateActiveSession((s) => ({
                      ...s,
                      params: { ...DEFAULT_PARAMS, useCustomSampling: true },
                    }))
                  }
                >
                  Reset Defaults
                </button>
              </div>
            ) : (
              <div className="muted" style={{ marginTop: 6 }}>
                Using the loaded model&apos;s built-in <code>generation_config.json</code> defaults.
              </div>
            )}
          </div>

          <div className="owui-control-section" style={{ marginTop: "auto" }}>
            <div className="row" style={{ justifyContent: "space-between" }}>
              <button
                type="button"
                className="btn"
                disabled={activeSession.messages.length === 0}
                onClick={() => exportMarkdown(activeSession)}
              >
                <Download size={13} /> Export MD
              </button>
              <button
                type="button"
                className="btn danger"
                disabled={activeSession.messages.length === 0 || streaming}
                onClick={() =>
                  updateActiveSession((s) => ({ ...s, title: "New Chat", messages: [] }))
                }
              >
                <Trash2 size={13} /> Clear
              </button>
            </div>
          </div>
        </aside>
      )}

      {/* Side-by-side Live HTML/SVG Artifact Drawer */}
      {artifactPreview && (
        <aside className="owui-artifact-drawer">
          <div className="owui-artifact-header">
            <div className="row">
              <strong>Live Preview</strong>
              <span className="pill">{artifactPreview.lang.toUpperCase()}</span>
            </div>
            <button
              type="button"
              className="owui-icon-btn"
              title="Close preview"
              onClick={() => setArtifactPreview(null)}
            >
              <X size={15} />
            </button>
          </div>
          <iframe
            className="owui-artifact-frame"
            title="Live HTML/SVG Artifact Preview"
            sandbox="allow-scripts"
            srcDoc={
              artifactPreview.lang === "svg"
                ? `<!DOCTYPE html><html><body style="margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b0e14;">${artifactPreview.code}</body></html>`
                : artifactPreview.code
            }
          />
        </aside>
      )}
    </div>
  );
}
