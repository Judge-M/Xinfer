import { useState } from "react";
import {
  ActionBarPrimitive,
  ComposerPrimitive,
  MessagePrimitive,
  useAuiState,
  type ReasoningMessagePartProps,
  type TextMessagePartProps,
  type ToolCallMessagePartProps,
} from "@assistant-ui/react";
import { useAgUiInterrupts, useAgUiSubmitInterruptResponses } from "@assistant-ui/react-ag-ui";
import {
  AlertTriangle,
  Bot,
  Brain,
  Check,
  ChevronDown,
  ChevronRight,
  Copy,
  FileText,
  Pencil,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Wrench,
  X,
} from "lucide-react";
import type { ChatTimings } from "../../types";
import { MarkdownRenderer, type PreviewArtifact } from "../MarkdownRenderer";

export function ReasoningPartView({ text }: ReasoningMessagePartProps) {
  const isRunning = useAuiState((s) => s.message.status?.type === "running");
  const [expanded, setExpanded] = useState(true);
  if (!text?.trim()) return null;

  return (
    <div className="owui-think-box">
      <button
        type="button"
        className="owui-think-toggle"
        onClick={() => setExpanded((v) => !v)}
      >
        <Brain size={13} />
        <span>{isRunning ? "Thinking..." : "Thought process"}</span>
        {expanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      </button>
      {expanded && <pre className="owui-think-body">{text}</pre>}
    </div>
  );
}

export function createMarkdownTextPart(onPreviewArtifact: (art: PreviewArtifact) => void) {
  return function MarkdownTextPart({ text }: TextMessagePartProps) {
    return <MarkdownRenderer content={text} onPreviewArtifact={onPreviewArtifact} />;
  };
}

export function ToolCallPartView({
  toolName,
  argsText,
  result,
  isError,
  status,
  approval,
  respondToApproval,
}: ToolCallMessagePartProps) {
  const [open, setOpen] = useState(Boolean(approval));
  const [submitting, setSubmitting] = useState(false);

  const needsApproval = Boolean(approval && approval.approved === undefined);
  const running = status?.type === "running";

  const handleDecision = async (approved: boolean) => {
    setSubmitting(true);
    try {
      await respondToApproval({ approved, ...(approved ? {} : { reason: "Denied by user in Local Mode." }) });
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className={`xinfer-tool-card ${needsApproval ? "needs-approval" : ""} ${isError ? "is-error" : ""}`}>
      <button
        type="button"
        className="xinfer-tool-header"
        onClick={() => setOpen((v) => !v)}
      >
        <div className="row" style={{ gap: 6 }}>
          <Wrench size={13} />
          <strong>{toolName}</strong>
          {running && <span className="pill warn">Running</span>}
          {!running && !needsApproval && result !== undefined && (
            <span className={`pill ${isError ? "err" : "ok"}`}>{isError ? "Error" : "Done"}</span>
          )}
          {needsApproval && <span className="pill warn">Approval Required</span>}
        </div>
        {open || needsApproval ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
      </button>

      {(open || needsApproval) && (
        <div className="xinfer-tool-body">
          {argsText && (
            <div>
              <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>Arguments</div>
              <pre className="xinfer-tool-pre">{argsText}</pre>
            </div>
          )}

          {needsApproval && (
            <div className="xinfer-approval-bar">
              <div className="row" style={{ gap: 6 }}>
                <ShieldAlert size={14} />
                <span>Local Mode requires approval before executing this host action.</span>
              </div>
              <div className="row">
                <button
                  type="button"
                  className="btn primary"
                  disabled={submitting}
                  onClick={() => void handleDecision(true)}
                >
                  <Check size={13} /> Approve &amp; Run
                </button>
                <button
                  type="button"
                  className="btn danger"
                  disabled={submitting}
                  onClick={() => void handleDecision(false)}
                >
                  <X size={13} /> Deny
                </button>
              </div>
            </div>
          )}

          {result !== undefined && (
            <div>
              <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>Result</div>
              <pre className="xinfer-tool-pre">
                {typeof result === "string" ? result : JSON.stringify(result, null, 2)}
              </pre>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export function InterruptApprovalBanner() {
  const interrupts = useAgUiInterrupts();
  const submitResponses = useAgUiSubmitInterruptResponses();
  const [busyId, setBusyId] = useState<string>("");

  if (!interrupts || interrupts.length === 0) return null;

  return (
    <div className="xinfer-interrupt-stack">
      {interrupts.map((intr) => {
        const metaText = intr.metadata ? JSON.stringify(intr.metadata, null, 2) : "";
        const busy = busyId === intr.id;
        return (
          <div key={intr.id} className="xinfer-interrupt-card">
            <div className="row" style={{ justifyContent: "space-between" }}>
              <div className="row">
                <AlertTriangle size={15} />
                <strong>Action Confirmation ({intr.reason})</strong>
              </div>
              <div className="row">
                <button
                  type="button"
                  className="btn primary"
                  disabled={busy}
                  onClick={async () => {
                    setBusyId(intr.id);
                    try {
                      await submitResponses([{ interruptId: intr.id, status: "resolved", payload: { approved: true } }]);
                    } finally {
                      setBusyId("");
                    }
                  }}
                >
                  <Check size={13} /> Approve
                </button>
                <button
                  type="button"
                  className="btn danger"
                  disabled={busy}
                  onClick={async () => {
                    setBusyId(intr.id);
                    try {
                      await submitResponses([
                        { interruptId: intr.id, status: "cancelled", payload: { approved: false } },
                      ]);
                    } finally {
                      setBusyId("");
                    }
                  }}
                >
                  <X size={13} /> Reject
                </button>
              </div>
            </div>
            {intr.message && <div style={{ fontSize: 13 }}>{intr.message}</div>}
            {metaText && <pre className="xinfer-tool-pre">{metaText}</pre>}
          </div>
        );
      })}
    </div>
  );
}

export function UserMessageView() {
  const attachments = useAuiState((s) => s.message.attachments ?? []);
  return (
    <MessagePrimitive.Root className="owui-turn owui-turn-user">
      <div className="owui-user-wrap">
        {attachments.length > 0 && (
          <div className="owui-msg-files">
            {attachments.map((att) => (
              <span key={att.id} className="owui-file-chip">
                <FileText size={12} /> {att.name}
              </span>
            ))}
          </div>
        )}
        <div className="owui-user-pill">
          <MessagePrimitive.Parts />
        </div>
        <ActionBarPrimitive.Root className="owui-msg-actions owui-msg-actions-right" hideWhenRunning>
          <ActionBarPrimitive.Edit className="owui-msg-action-btn" title="Edit message">
            <Pencil size={13} />
          </ActionBarPrimitive.Edit>
          <ActionBarPrimitive.Copy className="owui-msg-action-btn" title="Copy">
            <Copy size={13} />
          </ActionBarPrimitive.Copy>
        </ActionBarPrimitive.Root>
      </div>
    </MessagePrimitive.Root>
  );
}

export function UserEditComposerView() {
  return (
    <MessagePrimitive.Root className="owui-turn owui-turn-user">
      <ComposerPrimitive.Root className="owui-edit-box">
        <ComposerPrimitive.Input className="owui-edit-input" rows={3} />
        <div className="row" style={{ justifyContent: "flex-end", marginTop: 8 }}>
          <ComposerPrimitive.Cancel className="btn">Cancel</ComposerPrimitive.Cancel>
          <ComposerPrimitive.Send className="btn primary">Save &amp; Resend</ComposerPrimitive.Send>
        </div>
      </ComposerPrimitive.Root>
    </MessagePrimitive.Root>
  );
}

export function createAssistantMessageView(
  onPreviewArtifact: (art: PreviewArtifact) => void,
  modelLabel: string,
  timingsByRun: Record<string, ChatTimings>,
) {
  const MarkdownText = createMarkdownTextPart(onPreviewArtifact);

  return function AssistantMessageView() {
    const isLast = useAuiState((s) => s.message.isLast);
    const isRunning = useAuiState((s) => s.message.status?.type === "running");
    const runId = useAuiState((s) => String((s.message.metadata as Record<string, unknown> | undefined)?.runId ?? ""));
    const t = runId ? timingsByRun[runId] : undefined;
    const msgError = useAuiState((s) => {
      const st = s.message.status;
      return st?.type === "incomplete" && st.reason === "error" ? String(st.error ?? "Run error") : "";
    });

    return (
      <MessagePrimitive.Root className="owui-turn owui-turn-assistant">
        <div className="owui-assistant-avatar">
          <Sparkles size={15} />
        </div>
        <div className="owui-assistant-body">
          <div className="owui-assistant-header">
            <span className="owui-assistant-name">{modelLabel || "Xinfer Agent"}</span>
            {isLast && isRunning && <span className="owui-live-pill">Generating</span>}
          </div>

          <MessagePrimitive.Parts
            components={{
              Text: MarkdownText,
              Reasoning: ReasoningPartView,
              tools: { Fallback: ToolCallPartView },
            }}
          />

          <MessagePrimitive.Error>
            {msgError && (
              <div className="xinfer-msg-error">
                <Bot size={14} /> <span>{msgError}</span>
              </div>
            )}
          </MessagePrimitive.Error>

          <div className="owui-assistant-footer">
            <ActionBarPrimitive.Root className="owui-msg-actions" hideWhenRunning>
              <ActionBarPrimitive.Copy className="owui-msg-action-btn" title="Copy response">
                <Copy size={13} />
              </ActionBarPrimitive.Copy>
              <ActionBarPrimitive.Reload className="owui-msg-action-btn" title="Regenerate response">
                <RefreshCw size={13} />
              </ActionBarPrimitive.Reload>
            </ActionBarPrimitive.Root>

            {t && (
              <div className="owui-timings-bar">
                {t.decodePerSecond !== undefined && (
                  <span>
                    <b>{t.decodePerSecond.toFixed(1)}</b> tok/s
                  </span>
                )}
                {t.promptPerSecond !== undefined && (
                  <span>prefill {Math.round(t.promptPerSecond)} t/s</span>
                )}
                {t.cachedTokens !== undefined && t.cachedTokens > 0 && (
                  <span>{t.cachedTokens} cached</span>
                )}
                {t.draftTokens !== undefined && t.draftTokens > 0 && (
                  <span>
                    draft {t.acceptedTokens ?? 0}/{t.draftTokens}
                  </span>
                )}
              </div>
            )}
          </div>
        </div>
      </MessagePrimitive.Root>
    );
  };
}
