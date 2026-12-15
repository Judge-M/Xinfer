import { useEffect, useMemo, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import {
  Activity,
  AlertTriangle,
  ArrowUpCircle,
  Check,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FolderSearch,
  HardDrive,
  MessageSquare,
  Play,
  RefreshCw,
  Server,
  ShieldAlert,
  Square,
  Terminal,
  Trash2,
} from "lucide-react";
import { MODEL_CATALOG, CatalogEntry, VramTier } from "./catalog";
import { ChatPlayground } from "./components/ChatPlayground";
import { AgentSettingsPanel } from "./components/agent/AgentSettingsPanel";
import { agentApi, getAgentConnection } from "./components/agent/agentApi";
import type {
  AgentConnectionInfo,
  BackgroundTask,
  ByokModelOption,
  ConverterEnvStatus,
  ExecutionMode,
  HardwareSnapshot,
  MonitorSnapshot,
  ScannedArtifact,
  SwapModel,
  SwapStatus,
} from "./types";

type Tab = "agent" | "models" | "api" | "settings";

export default function App() {
  const [tab, setTab] = useState<Tab>("agent");
  const [swapUrl, setSwapUrl] = useState("http://127.0.0.1:8080");
  const [appVersion, setAppVersion] = useState("0.6.0");
  const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
  const [models, setModels] = useState<SwapModel[]>([]);
  const [status, setStatus] = useState<SwapStatus | null>(null);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [agentConn, setAgentConn] = useState<AgentConnectionInfo | null>(null);
  const [byokModels, setByokModels] = useState<ByokModelOption[]>([]);
  const [defaultAgentMode, setDefaultAgentMode] = useState<ExecutionMode>("container");
  const [defaultWorkspaceDir, setDefaultWorkspaceDir] = useState<string>("");

  useEffect(() => {
    invoke<{ app_version?: string; swap_url: string }>("get_default_paths")
      .then((paths) => {
        if (paths.app_version) setAppVersion(paths.app_version);
        setSwapUrl(paths.swap_url);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    const refresh = async () => {
      try {
        const [hw, st, mod] = await Promise.all([
          fetch(`${swapUrl}/api/hardware`),
          fetch(`${swapUrl}/swap/status`),
          fetch(`${swapUrl}/swap/models`),
        ]);
        if (hw.ok) setHardware(await hw.json());
        if (st.ok) setStatus(await st.json());
        if (mod.ok) {
          const body = await mod.json();
          setModels(body.data ?? []);
        }
      } catch {}
    };
    void refresh();
    const t = setInterval(refresh, 3000);
    return () => clearInterval(t);
  }, [swapUrl]);

  useEffect(() => {
    getAgentConnection().then(setAgentConn).catch(() => {});
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span>XINFER</span>
          <span className="brand-badge">v{appVersion}</span>
        </div>
        <div className="hw-strip">
          {hardware?.gpu && (
            <span className="pill ok">
              <Cpu size={12} /> GPU ready
            </span>
          )}
          <span className="pill ok">DirectStorage</span>
        </div>
      </header>

      <div className="main-layout">
        <aside className="sidebar">
          <button className={`nav-btn ${tab === "agent" ? "active" : ""}`} onClick={() => setTab("agent")}>
            <MessageSquare size={16} /> Agent
          </button>
          <button className={`nav-btn ${tab === "models" ? "active" : ""}`} onClick={() => setTab("models")}>
            <HardDrive size={16} /> Models
          </button>
          <button className={`nav-btn ${tab === "api" ? "active" : ""}`} onClick={() => setTab("api")}>
            <Terminal size={16} /> API
          </button>
          <button className={`nav-btn ${tab === "settings" ? "active" : ""}`} onClick={() => setTab("settings")}>
            <Activity size={16} /> Settings
          </button>
          <div className="sidebar-footer">
            <div>Swap Proxy: <code>{swapUrl}</code></div>
            <div>Xinfer v{appVersion}</div>
          </div>
        </aside>

        <main className={`content ${tab === "agent" ? "content-chat" : ""}`}>
          {tab === "agent" && (
            <ChatPlayground
              swapUrl={swapUrl}
              models={models}
              byokModels={byokModels}
              status={status}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              onOpenModelsTab={() => setTab("models")}
              onOpenSettingsTab={() => setTab("settings")}
              agentConn={agentConn}
              defaultMode={defaultAgentMode}
              defaultWorkspaceDir={defaultWorkspaceDir}
            />
          )}

          {tab === "models" && (
            <div>
              <h2 className="card-title">Models</h2>
              <p className="muted">Model catalog and swap management will appear here.</p>
              <div className="grid-2" style={{ marginTop: 16 }}>
                {MODEL_CATALOG.slice(0, 6).map((m) => (
                  <div key={m.id} className="model-card">
                    <div className="model-card-title">{m.name || m.id}</div>
                    <div className="model-card-meta">{m.vramTier}</div>
                    <div className="model-card-desc">{m.notes || "Ready to install."}</div>
                    <button className="btn primary">Install</button>
                  </div>
                ))}
              </div>
            </div>
          )}

          {tab === "api" && (
            <div className="card">
              <h2 className="card-title">API</h2>
              <p className="muted">OpenAI-compatible endpoint at <code>{swapUrl}/v1</code></p>
              <AgentSettingsPanel agentConn={agentConn} />
            </div>
          )}

          {tab === "settings" && (
            <div className="card">
              <h2 className="card-title">Settings</h2>
              <p className="muted">Paths, updates, and preferences.</p>
            </div>
          )}
        </main>
      </div>
    </div>
  );
}