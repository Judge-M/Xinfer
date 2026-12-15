import { useEffect, useState } from "react";
import {
  BookOpen,
  Bot,
  Brain,
  Check,
  Container,
  FolderOpen,
  KeyRound,
  Plug,
  Plus,
  RefreshCw,
  Search,
  ShieldCheck,
  Terminal,
  Trash2,
} from "lucide-react";
import type {
  AgentConfigSnapshot,
  AgentConnectionInfo,
  DockerStatus,
  McpPreset,
  McpServerConfig,
  MemoryOverview,
  ObsidianPolicy,
  ObsidianStatus,
} from "../../types";
import {
  agentApi,
  pickNativeFolder,
  restartAgentServer,
  setupAgentPythonEnv,
} from "./agentApi";

interface AgentSettingsPanelProps {
  conn: AgentConnectionInfo | null;
  onConnUpdated: (c: AgentConnectionInfo) => void;
  onConfigSaved?: () => void;
  onNotice?: (msg: string) => void;
}

type ProviderKey = "openai" | "anthropic" | "gemini" | "custom";

const PROVIDER_LABELS: Record<ProviderKey, { title: string; placeholderUrl: string; placeholderModels: string }> = {
  openai: {
    title: "OpenAI",
    placeholderUrl: "https://api.openai.com/v1",
    placeholderModels: "gpt-4o, gpt-4.1, o3-mini",
  },
  anthropic: {
    title: "Anthropic Claude",
    placeholderUrl: "https://api.anthropic.com",
    placeholderModels: "claude-sonnet-4-20250514, claude-3-7-sonnet-latest",
  },
  gemini: {
    title: "Google Gemini",
    placeholderUrl: "https://generativelanguage.googleapis.com/v1beta/openai/",
    placeholderModels: "gemini-2.5-pro, gemini-2.5-flash",
  },
  custom: {
    title: "Custom OpenAI-Compatible Endpoint",
    placeholderUrl: "http://127.0.0.1:11434/v1",
    placeholderModels: "my-custom-model",
  },
};

export function AgentSettingsPanel({
  conn,
  onConnUpdated,
  onConfigSaved,
  onNotice,
}: AgentSettingsPanelProps) {
  const [config, setConfig] = useState<AgentConfigSnapshot | null>(null);
  const [docker, setDocker] = useState<DockerStatus | null>(null);
  const [memory, setMemory] = useState<MemoryOverview | null>(null);
  const [obsidian, setObsidian] = useState<ObsidianStatus | null>(null);
  const [presets, setPresets] = useState<McpPreset[]>([]);
  const [busy, setBusy] = useState<string>("");

  // Local editable drafts
  const [scratchpadDraft, setScratchpadDraft] = useState("");
  const [newFactText, setNewFactText] = useState("");
  const [newFactCategory, setNewFactCategory] = useState("preference");
  const [obsidianSearchQuery, setObsidianSearchQuery] = useState("");
  const [obsidianHits, setObsidianHits] = useState<
    Array<{ path: string; title: string; score: number; snippet: string }>
  >([]);

  // New MCP server form
  const [mcpName, setMcpName] = useState("");
  const [mcpTransport, setMcpTransport] = useState<"stdio" | "http" | "sse">("stdio");
  const [mcpCommand, setMcpCommand] = useState("");
  const [mcpArgsText, setMcpArgsText] = useState("");
  const [mcpUrl, setMcpUrl] = useState("");
  const [mcpTestMsg, setMcpTestMsg] = useState<Record<string, string>>({});

  const refreshAll = async () => {
    if (!conn || !conn.agent_url) return;
    try {
      const [cfg, dkr, mem, obs, pre] = await Promise.all([
        agentApi.getConfig(conn),
        agentApi.dockerStatus(conn),
        agentApi.getMemory(conn),
        agentApi.obsidianStatus(conn),
        agentApi.mcpPresets(conn),
      ]);
      setConfig(cfg);
      setDocker(dkr);
      setMemory(mem);
      setScratchpadDraft(mem.scratchpad);
      setObsidian(obs);
      setPresets(pre);
    } catch {
      // Host agent server might not be running yet
    }
  };

  useEffect(() => {
    void refreshAll();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [conn?.agent_url, conn?.agent_token, conn?.running]);

  const saveConfigPatch = async (patch: Record<string, unknown>, message?: string) => {
    if (!conn) return;
    setBusy("saving-config");
    try {
      const updated = await agentApi.updateConfig(conn, patch);
      setConfig(updated);
      onConfigSaved?.();
      await refreshAll();
      if (message) onNotice?.(message);
    } catch (err) {
      onNotice?.(`Failed saving settings: ${String(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleInstallPythonEnv = async () => {
    setBusy("python-setup");
    onNotice?.("Setting up %LOCALAPPDATA%\\Xinfer\\agent-venv and starting Agent Service...");
    try {
      const nextConn = await setupAgentPythonEnv();
      onConnUpdated(nextConn);
      onNotice?.("Agent Python runtime installed and running.");
    } catch (err) {
      onNotice?.(`Agent Python setup failed: ${String(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleRestartAgent = async () => {
    setBusy("restart-agent");
    try {
      const nextConn = await restartAgentServer();
      onConnUpdated(nextConn);
      onNotice?.("Restarted Xinfer Agent host control plane.");
    } catch (err) {
      onNotice?.(`Restart failed: ${String(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleBuildDocker = async () => {
    if (!conn) return;
    setBusy("docker-build");
    onNotice?.("Building xinfer-agent-sandbox:latest Docker image...");
    try {
      const res = await agentApi.dockerBuild(conn);
      await refreshAll();
      onNotice?.(res.ok ? "Docker sandbox image is ready." : `Docker build failed: ${res.output ?? ""}`);
    } catch (err) {
      onNotice?.(`Docker build failed: ${String(err)}`);
    } finally {
      setBusy("");
    }
  };

  const handleSaveScratchpad = async () => {
    if (!conn) return;
    setBusy("scratchpad");
    try {
      const res = await agentApi.updateScratchpad(conn, scratchpadDraft, "replace");
      setScratchpadDraft(res.scratchpad);
      await refreshAll();
      onNotice?.(
        res.truncated
          ? `MEMORY.md saved (trimmed to ${res.cap_bytes} byte cap).`
          : `Saved MEMORY.md (${res.bytes_used}/${res.cap_bytes} bytes).`,
      );
    } catch (err) {
      onNotice?.(String(err));
    } finally {
      setBusy("");
    }
  };

  const handleAddFact = async () => {
    if (!conn || !newFactText.trim()) return;
    setBusy("add-fact");
    try {
      await agentApi.addMemoryFact(conn, newFactText.trim(), newFactCategory.trim() || "general");
      setNewFactText("");
      await refreshAll();
      onNotice?.("Saved memory fact to SQLite FTS5.");
    } catch (err) {
      onNotice?.(String(err));
    } finally {
      setBusy("");
    }
  };

  const handleObsidianReindex = async (embed: boolean) => {
    if (!conn) return;
    setBusy(embed ? "obs-embed" : "obs-reindex");
    try {
      const res = await agentApi.obsidianReindex(conn, embed);
      await refreshAll();
      onNotice?.(res.ok ? "Obsidian QMD index updated cleanly." : `QMD error: ${String(res.error ?? res.update_stderr ?? "")}`);
    } catch (err) {
      onNotice?.(String(err));
    } finally {
      setBusy("");
    }
  };

  const handleObsidianSearch = async () => {
    if (!conn || !obsidianSearchQuery.trim()) return;
    setBusy("obs-search");
    try {
      const res = await agentApi.obsidianSearch(conn, obsidianSearchQuery.trim());
      setObsidianHits(res.results);
    } catch (err) {
      onNotice?.(String(err));
    } finally {
      setBusy("");
    }
  };

  const handleAddCustomMcp = async () => {
    if (!config || !mcpName.trim()) return;
    const id = mcpName.trim().toLowerCase().replace(/[^a-z0-9_-]+/g, "-");
    const entry: McpServerConfig = {
      id,
      name: mcpName.trim(),
      enabled: true,
      transport: mcpTransport,
      command: mcpTransport === "stdio" ? mcpCommand.trim() : "",
      args: mcpTransport === "stdio" ? mcpArgsText.trim().split(/\s+/).filter(Boolean) : [],
      url: mcpTransport !== "stdio" ? mcpUrl.trim() : "",
      headers: {},
      env: {},
    };
    await saveConfigPatch(
      { mcp_servers: [...config.mcp_servers.filter((s) => s.id !== id), entry] },
      `Added MCP server '${entry.name}'.`,
    );
    setMcpName("");
    setMcpCommand("");
    setMcpArgsText("");
    setMcpUrl("");
  };

  const handleAddPreset = async (preset: McpPreset) => {
    if (!config) return;
    const entry: McpServerConfig = {
      id: preset.id,
      name: preset.name,
      enabled: true,
      transport: preset.transport,
      command: preset.command,
      args: preset.args,
      url: preset.url,
      headers: {},
      env: preset.env,
    };
    await saveConfigPatch(
      { mcp_servers: [...config.mcp_servers.filter((s) => s.id !== preset.id), entry] },
      `Added MCP preset '${preset.name}'.`,
    );
  };

  return (
    <div style={{ display: "grid", gap: 16 }}>
      {/* 1. Host Agent Service & Docker Sandbox */}
      <div className="panel">
        <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
          <div className="row">
            <Bot size={16} />
            <h2 style={{ margin: 0 }}>Agent Runtime &amp; Containerized Sandbox</h2>
          </div>
          <div className="row">
            <span className={`pill ${conn?.running ? "ok" : "warn"}`}>
              {conn?.running ? `Host Agent Active (${conn.agent_url})` : "Host Agent Stopped"}
            </span>
            <button type="button" className="btn" disabled={!!busy} onClick={handleRestartAgent}>
              <RefreshCw size={13} /> Restart Agent
            </button>
            <button type="button" className="btn primary" disabled={!!busy} onClick={handleInstallPythonEnv}>
              Setup Python Runtime
            </button>
          </div>
        </div>

        {conn?.error && (
          <div className="banner" style={{ marginBottom: 10 }}>
            <span>{conn.error}</span>
          </div>
        )}

        {config && (
          <div className="grid-2">
            <div>
              <div className="muted" style={{ marginBottom: 6 }}>Default Execution Mode</div>
              <div className="row">
                <button
                  type="button"
                  className={`btn ${config.execution.default_mode === "container" ? "primary" : ""}`}
                  onClick={() =>
                    void saveConfigPatch(
                      { execution: { default_mode: "container" } },
                      "Default mode set to Containerized Sandbox.",
                    )
                  }
                >
                  <Container size={14} /> Containerized (Default)
                </button>
                <button
                  type="button"
                  className={`btn ${config.execution.default_mode === "local" ? "primary" : ""}`}
                  onClick={() =>
                    void saveConfigPatch(
                      { execution: { default_mode: "local" } },
                      "Default mode set to Local Mode (inline tool approval enabled).",
                    )
                  }
                >
                  <Terminal size={14} /> Local Mode (Host + Approval)
                </button>
              </div>
              <p className="muted" style={{ fontSize: 12, marginTop: 8 }}>
                Containerized mode mounts only the chosen workspace into <code>/workspace</code> and reaches{" "}
                <code>xinfer-swap</code> + Tier 1/2 memory strictly over authenticated host bridges.
              </p>
            </div>

            <div>
              <div className="muted" style={{ marginBottom: 6 }}>Mounted Workspace Folder (/workspace)</div>
              <div className="row">
                <input
                  value={config.execution.workspace_dir}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      execution: { ...config.execution, workspace_dir: e.target.value },
                    })
                  }
                  placeholder="D:\Projects\my-repo (optional)"
                />
                <button
                  type="button"
                  className="btn"
                  onClick={async () => {
                    const folder = await pickNativeFolder(
                      config.execution.workspace_dir,
                      "Select Workspace Folder Mounted Into Container",
                    );
                    if (folder) {
                      await saveConfigPatch(
                        { execution: { workspace_dir: folder } },
                        `Workspace set to ${folder}`,
                      );
                    }
                  }}
                >
                  <FolderOpen size={14} /> Browse
                </button>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() =>
                    void saveConfigPatch(
                      { execution: { workspace_dir: config.execution.workspace_dir } },
                      "Updated workspace directory.",
                    )
                  }
                >
                  Save
                </button>
              </div>
            </div>
          </div>
        )}

        {docker && (
          <div className="row" style={{ marginTop: 12, justifyContent: "space-between" }}>
            <div className="row">
              <span className={`pill ${docker.docker_running ? "ok" : "warn"}`}>
                Docker: {docker.docker_running ? `Running v${docker.server_version ?? ""}` : docker.error || "Not Running"}
              </span>
              <span className={`pill ${docker.image_ready ? "ok" : "warn"}`}>
                Sandbox Image: {docker.image_ready ? docker.image_name : "Not Built"}
              </span>
              {docker.active_container && (
                <span className="pill ok">Active: {docker.active_container}</span>
              )}
            </div>
            <button
              type="button"
              className="btn"
              disabled={!docker.docker_running || busy === "docker-build"}
              onClick={handleBuildDocker}
            >
              <Container size={14} /> {docker.image_ready ? "Rebuild Sandbox Image" : "Build Sandbox Image"}
            </button>
          </div>
        )}
      </div>

      {/* 2. Cloud BYOK Providers */}
      {config && (
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <div className="row">
              <KeyRound size={16} />
              <h2 style={{ margin: 0 }}>BYOK Cloud Model Providers (Optional)</h2>
            </div>
            <span className="muted" style={{ fontSize: 12 }}>
              Stored locally under <code>%LOCALAPPDATA%\Xinfer\agent\config.json</code>. Local Xinfer extensions are stripped for cloud targets.
            </span>
          </div>

          <div className="grid-2">
            {(Object.keys(PROVIDER_LABELS) as ProviderKey[]).map((pkey) => {
              const pcfg = config.byok_providers[pkey];
              const meta = PROVIDER_LABELS[pkey];
              return (
                <div key={pkey} className="catalog-card">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <strong>{meta.title}</strong>
                    <label className="row" style={{ gap: 6, cursor: "pointer" }}>
                      <input
                        type="checkbox"
                        checked={pcfg.enabled}
                        onChange={(e) => {
                          const next = { ...pcfg, enabled: e.target.checked };
                          setConfig({
                            ...config,
                            byok_providers: { ...config.byok_providers, [pkey]: next },
                          });
                        }}
                      />
                      <span style={{ fontSize: 12 }}>Enable</span>
                    </label>
                  </div>
                  <div className="muted" style={{ fontSize: 12 }}>API Key {pcfg.has_key ? "(Saved)" : ""}</div>
                  <input
                    type="password"
                    value={pcfg.api_key}
                    onChange={(e) => {
                      const next = { ...pcfg, api_key: e.target.value };
                      setConfig({
                        ...config,
                        byok_providers: { ...config.byok_providers, [pkey]: next },
                      });
                    }}
                    placeholder="Paste API key..."
                  />
                  <div className="muted" style={{ fontSize: 12 }}>Base URL</div>
                  <input
                    value={pcfg.base_url}
                    onChange={(e) => {
                      const next = { ...pcfg, base_url: e.target.value };
                      setConfig({
                        ...config,
                        byok_providers: { ...config.byok_providers, [pkey]: next },
                      });
                    }}
                    placeholder={meta.placeholderUrl}
                  />
                  <div className="muted" style={{ fontSize: 12 }}>Model IDs (comma-separated)</div>
                  <input
                    value={pcfg.models.join(", ")}
                    onChange={(e) => {
                      const models = e.target.value
                        .split(",")
                        .map((s) => s.trim())
                        .filter(Boolean);
                      setConfig({
                        ...config,
                        byok_providers: {
                          ...config.byok_providers,
                          [pkey]: { ...pcfg, models },
                        },
                      });
                    }}
                    placeholder={meta.placeholderModels}
                  />
                  <div className="row" style={{ justifyContent: "flex-end", marginTop: 4 }}>
                    <button
                      type="button"
                      className="btn primary"
                      onClick={() =>
                        void saveConfigPatch(
                          { byok_providers: { [pkey]: pcfg } },
                          `Saved ${meta.title} BYOK configuration.`,
                        )
                      }
                    >
                      Save {meta.title}
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* 3. Tier 1 Lightweight Working Memory */}
      {memory && (
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <div className="row">
              <Brain size={16} />
              <h2 style={{ margin: 0 }}>Tier 1 Host Working Memory (MEMORY.md + SQLite FTS5)</h2>
            </div>
            <div className="row">
              <span className="pill ok">
                MEMORY.md: {memory.stats.scratchpad_bytes}/{memory.stats.scratchpad_cap_bytes} B
              </span>
              <span className="pill ok">SQLite Facts: {memory.stats.total_facts}</span>
            </div>
          </div>

          <div className="grid-2">
            <div>
              <div className="row" style={{ justifyContent: "space-between", marginBottom: 6 }}>
                <span className="muted">Active Scratchpad (injected into agent context)</span>
                <button type="button" className="btn primary" disabled={busy === "scratchpad"} onClick={handleSaveScratchpad}>
                  <Check size={13} /> Save MEMORY.md
                </button>
              </div>
              <textarea
                rows={9}
                value={scratchpadDraft}
                onChange={(e) => setScratchpadDraft(e.target.value)}
                style={{ fontFamily: "ui-monospace, monospace", fontSize: 12 }}
              />
            </div>

            <div>
              <div className="muted" style={{ marginBottom: 6 }}>Add Fact to BM25 Memory Store</div>
              <div className="row" style={{ marginBottom: 8 }}>
                <input
                  value={newFactCategory}
                  onChange={(e) => setNewFactCategory(e.target.value)}
                  placeholder="category"
                  style={{ maxWidth: 120 }}
                />
                <input
                  value={newFactText}
                  onChange={(e) => setNewFactText(e.target.value)}
                  placeholder="Fact or preference to remember..."
                />
                <button type="button" className="btn primary" onClick={handleAddFact}>
                  <Plus size={14} /> Add
                </button>
              </div>
              <div style={{ maxHeight: 195, overflowY: "auto", display: "grid", gap: 6 }}>
                {memory.recent.length === 0 ? (
                  <div className="muted" style={{ fontSize: 12 }}>No saved memory facts yet.</div>
                ) : (
                  memory.recent.map((fact) => (
                    <div key={fact.id} className="catalog-card" style={{ padding: 8 }}>
                      <div className="row" style={{ justifyContent: "space-between" }}>
                        <span className="badge">{fact.category}</span>
                        <button
                          type="button"
                          className="btn danger"
                          style={{ padding: "2px 6px" }}
                          onClick={async () => {
                            if (!conn) return;
                            await agentApi.deleteMemoryFact(conn, fact.id);
                            await refreshAll();
                          }}
                        >
                          <Trash2 size={12} />
                        </button>
                      </div>
                      <div style={{ fontSize: 12 }}>{fact.content}</div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* 4. Tier 2 Obsidian Vault via QMD */}
      {config && (
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <div className="row">
              <BookOpen size={16} />
              <h2 style={{ margin: 0 }}>Tier 2 Obsidian Vault (QMD Engine)</h2>
            </div>
            <div className="row">
              <span className="pill ok">
                <ShieldCheck size={12} /> .obsidian/ Hard-Blocked
              </span>
              {obsidian && (
                <span className={`pill ${obsidian.qmd_installed ? "ok" : "warn"}`}>
                  {obsidian.qmd_installed ? `QMD Ready (${obsidian.note_count} notes)` : "QMD Missing (Fallback Search Active)"}
                </span>
              )}
            </div>
          </div>

          <div className="grid-2">
            <div>
              <div className="muted" style={{ marginBottom: 6 }}>Obsidian Vault Folder</div>
              <div className="row">
                <input
                  value={config.obsidian.vault_path}
                  onChange={(e) =>
                    setConfig({
                      ...config,
                      obsidian: { ...config.obsidian, vault_path: e.target.value },
                    })
                  }
                  placeholder="D:\Notes\MyObsidianVault"
                />
                <button
                  type="button"
                  className="btn"
                  onClick={async () => {
                    const folder = await pickNativeFolder(config.obsidian.vault_path, "Select Obsidian Vault Folder");
                    if (folder) {
                      await saveConfigPatch({ obsidian: { vault_path: folder } }, `Obsidian vault set to ${folder}`);
                    }
                  }}
                >
                  <FolderOpen size={14} /> Browse
                </button>
                <button
                  type="button"
                  className="btn primary"
                  onClick={() =>
                    void saveConfigPatch(
                      { obsidian: { vault_path: config.obsidian.vault_path } },
                      "Saved Obsidian vault path.",
                    )
                  }
                >
                  Save
                </button>
              </div>
            </div>

            <div>
              <div className="muted" style={{ marginBottom: 6 }}>Vault Write Policy</div>
              <div className="row">
                {(
                  [
                    { id: "read_only", label: "Read-Only (Default)" },
                    { id: "inbox_only", label: "Inbox-Only (Xinfer-Inbox/)" },
                    { id: "disabled", label: "Disabled" },
                  ] as Array<{ id: ObsidianPolicy; label: string }>
                ).map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    className={`btn ${config.obsidian.policy === opt.id ? "primary" : ""}`}
                    onClick={() =>
                      void saveConfigPatch(
                        { obsidian: { policy: opt.id } },
                        `Obsidian vault policy set to ${opt.label}.`,
                      )
                    }
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="row" style={{ marginTop: 10, justifyContent: "space-between" }}>
            <div className="row" style={{ flex: 1 }}>
              <input
                value={obsidianSearchQuery}
                onChange={(e) => setObsidianSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleObsidianSearch();
                }}
                placeholder="Test Obsidian QMD search..."
              />
              <button type="button" className="btn" onClick={() => void handleObsidianSearch()}>
                <Search size={13} /> Search Vault
              </button>
            </div>
            <div className="row">
              <button type="button" className="btn" disabled={!!busy} onClick={() => void handleObsidianReindex(false)}>
                <RefreshCw size={13} /> Reindex Notes
              </button>
              <button type="button" className="btn" disabled={!!busy} onClick={() => void handleObsidianReindex(true)}>
                Build Vector Embeddings
              </button>
            </div>
          </div>

          {obsidianHits.length > 0 && (
            <div style={{ marginTop: 10, display: "grid", gap: 6 }}>
              {obsidianHits.map((h) => (
                <div key={h.path} className="catalog-card" style={{ padding: 8 }}>
                  <strong>{h.path}</strong>
                  <div className="muted" style={{ fontSize: 12 }}>{h.snippet}</div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}

      {/* 5. Extensible MCP Servers */}
      {config && (
        <div className="panel">
          <div className="row" style={{ justifyContent: "space-between", marginBottom: 10 }}>
            <div className="row">
              <Plug size={16} />
              <h2 style={{ margin: 0 }}>MCP Servers (Extensible Ecosystem)</h2>
            </div>
            <div className="row">
              {presets.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  className="btn"
                  title={p.description}
                  onClick={() => void handleAddPreset(p)}
                >
                  <Plus size={12} /> {p.name}
                </button>
              ))}
            </div>
          </div>

          <div className="row" style={{ marginBottom: 12 }}>
            <input
              value={mcpName}
              onChange={(e) => setMcpName(e.target.value)}
              placeholder="Server Name (e.g. Memory Service)"
              style={{ maxWidth: 200 }}
            />
            <select
              value={mcpTransport}
              onChange={(e) => setMcpTransport(e.target.value as "stdio" | "http" | "sse")}
              style={{ maxWidth: 120 }}
            >
              <option value="stdio">stdio</option>
              <option value="http">http</option>
              <option value="sse">sse</option>
            </select>
            {mcpTransport === "stdio" ? (
              <>
                <input
                  value={mcpCommand}
                  onChange={(e) => setMcpCommand(e.target.value)}
                  placeholder="Command (e.g. npx / python)"
                />
                <input
                  value={mcpArgsText}
                  onChange={(e) => setMcpArgsText(e.target.value)}
                  placeholder="Args (space-separated)"
                />
              </>
            ) : (
              <input
                value={mcpUrl}
                onChange={(e) => setMcpUrl(e.target.value)}
                placeholder="http://127.0.0.1:8765/mcp"
              />
            )}
            <button type="button" className="btn primary" onClick={() => void handleAddCustomMcp()}>
              <Plus size={14} /> Add Server
            </button>
          </div>

          {config.mcp_servers.length === 0 ? (
            <div className="muted" style={{ fontSize: 12 }}>
              Built-in Host Tier 1 Memory and Tier 2 Obsidian MCPs are always active. Add optional third-party MCP servers or presets above.
            </div>
          ) : (
            <div style={{ display: "grid", gap: 8 }}>
              {config.mcp_servers.map((srv) => (
                <div key={srv.id} className="catalog-card">
                  <div className="row" style={{ justifyContent: "space-between" }}>
                    <div className="row">
                      <input
                        type="checkbox"
                        checked={srv.enabled}
                        onChange={(e) => {
                          const updated = config.mcp_servers.map((item) =>
                            item.id === srv.id ? { ...item, enabled: e.target.checked } : item,
                          );
                          void saveConfigPatch({ mcp_servers: updated });
                        }}
                      />
                      <strong>{srv.name}</strong>
                      <span className="badge">{srv.transport}</span>
                      <span className="muted" style={{ fontSize: 12 }}>
                        {srv.transport === "stdio" ? `${srv.command} ${srv.args.join(" ")}` : srv.url}
                      </span>
                    </div>
                    <div className="row">
                      <button
                        type="button"
                        className="btn"
                        onClick={async () => {
                          if (!conn) return;
                          const res = await agentApi.mcpTest(conn, srv);
                          setMcpTestMsg((prev) => ({
                            ...prev,
                            [srv.id]: `${res.ok ? "OK" : "FAIL"}: ${res.detail}`,
                          }));
                        }}
                      >
                        Test
                      </button>
                      <button
                        type="button"
                        className="btn danger"
                        onClick={() =>
                          void saveConfigPatch(
                            { mcp_servers: config.mcp_servers.filter((item) => item.id !== srv.id) },
                            `Removed MCP server '${srv.name}'.`,
                          )
                        }
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  </div>
                  {mcpTestMsg[srv.id] && (
                    <div className="muted" style={{ fontSize: 12 }}>{mcpTestMsg[srv.id]}</div>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
