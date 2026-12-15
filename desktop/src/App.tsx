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

type Tab = "models" | "chat" | "telemetry" | "api";

interface ReleaseUpdateInfo {
  latestTag: string;
  releaseName: string;
  body: string;
  htmlUrl: string;
  setupAssetName: string;
  setupAssetUrl: string;
  setupAssetSize: number;
  hasUpdate: boolean;
}

const GITHUB_RELEASES_API = "https://api.github.com/repos/Judge-M/Xinfer/releases/latest";
const GITHUB_RELEASES_WEB = "https://github.com/Judge-M/Xinfer/releases";

const parseSemver = (v: string): [number, number, number] => {
  const clean = v.trim().replace(/^v/i, "").split("-")[0];
  const parts = clean.split(".").map((n) => Number.parseInt(n, 10) || 0);
  return [parts[0] ?? 0, parts[1] ?? 0, parts[2] ?? 0];
};

const isNewerVersion = (latest: string, current: string): boolean => {
  const a = parseSemver(latest);
  const b = parseSemver(current);
  for (let i = 0; i < 3; i++) {
    if (a[i] !== b[i]) return a[i] > b[i];
  }
  return false;
};

const fmtGiB = (bytes?: number): string => {
  if (!bytes || bytes <= 0) return "0 GiB";
  return `${(bytes / 1024 ** 3).toFixed(1)} GiB`;
};

const fmtSpeed = (bps?: number): string => {
  if (!bps || bps <= 0) return "";
  const mb = bps / (1024 * 1024);
  return mb >= 1 ? `${mb.toFixed(1)} MB/s` : `${(bps / 1024).toFixed(0)} KB/s`;
};

export default function App() {
  const [tab, setTab] = useState<Tab>("models");
  const [swapUrl, setSwapUrl] = useState("http://127.0.0.1:8080");
  const [wcacheDir, setWcacheDir] = useState("C:\\AI\\xinfer-wcache");
  const [diskKvDir, setDiskKvDir] = useState("C:\\AI\\xinfer-disk-kv");
  const [scanDir, setScanDir] = useState("C:\\AI\\models");

  const [hardware, setHardware] = useState<HardwareSnapshot | null>(null);
  const [converterEnv, setConverterEnv] = useState<ConverterEnvStatus | null>(null);
  const [status, setStatus] = useState<SwapStatus | null>(null);
  const [models, setModels] = useState<SwapModel[]>([]);
  const [scanned, setScanned] = useState<ScannedArtifact[]>([]);
  const [tasks, setTasks] = useState<BackgroundTask[]>([]);
  const [monitor, setMonitor] = useState<MonitorSnapshot | null>(null);
  const [logs, setLogs] = useState<string[]>([]);
  const [notice, setNotice] = useState<string>("");
  const [hfToken, setHfToken] = useState<string>("");
  const [filterUncensored, setFilterUncensored] = useState<"all" | "standard" | "uncensored">("all");
  const [filterVram, setFilterVram] = useState<"all" | VramTier>("all");

  // App version & self-update state
  const [appVersion, setAppVersion] = useState("0.6.0");
  const [updateInfo, setUpdateInfo] = useState<ReleaseUpdateInfo | null>(null);
  const [checkingUpdate, setCheckingUpdate] = useState(false);
  const [updatingApp, setUpdatingApp] = useState(false);
  const [updateStatusText, setUpdateStatusText] = useState("");
  const [updateBannerDismissed, setUpdateBannerDismissed] = useState(false);

  // Chat & Agent Workbench state
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [copiedKey, setCopiedKey] = useState<string>("");
  const [agentConn, setAgentConn] = useState<AgentConnectionInfo | null>(null);
  const [byokModels, setByokModels] = useState<ByokModelOption[]>([]);
  const [defaultAgentMode, setDefaultAgentMode] = useState<ExecutionMode>("container");
  const [defaultWorkspaceDir, setDefaultWorkspaceDir] = useState<string>("");

  // Quick register form
  const [newId, setNewId] = useState("");
  const [newPath, setNewPath] = useState("");
  const [newPreset, setNewPreset] = useState<"dense_16gb" | "moe_16gb_32gb">("dense_16gb");
  const [newUncensored, setNewUncensored] = useState(false);

  // Agent / MCP connect smoke check
  const [connectCheckBusy, setConnectCheckBusy] = useState(false);
  const [connectCheckResult, setConnectCheckResult] = useState<{
    ok: boolean;
    message?: string;
    active_model?: string;
    latency_ms?: number;
    reply?: string;
    inference_tested?: boolean;
    error?: string;
  } | null>(null);

  const runConnectCheck = async () => {
    setConnectCheckBusy(true);
    try {
      const res = await fetch(`${swapUrl}/api/connect-check`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: selectedModel || undefined }),
      });
      const body = await res.json();
      setConnectCheckResult(body);
    } catch (err) {
      setConnectCheckResult({ ok: false, error: String(err) });
    } finally {
      setConnectCheckBusy(false);
    }
  };

  const checkForUpdates = async (silent: boolean, versionOverride?: string) => {
    const activeVersion = versionOverride ?? appVersion;
    setCheckingUpdate(true);
    try {
      const res = await fetch(GITHUB_RELEASES_API, {
        headers: { Accept: "application/vnd.github+json" },
      });
      if (res.status === 404) {
        setUpdateInfo(null);
        if (!silent) setNotice(`Xinfer v${activeVersion} is up to date (no published releases found).`);
        return;
      }
      if (!res.ok) {
        throw new Error(`GitHub API HTTP ${res.status}`);
      }
      const data = await res.json();
      const latestTag = String(data.tag_name ?? "").trim();
      const assets: Array<{ name?: string; browser_download_url?: string; size?: number }> = Array.isArray(data.assets)
        ? data.assets
        : [];
      const setupAsset =
        assets.find((a) => typeof a.name === "string" && a.name.toLowerCase().endsWith("-setup.exe")) ??
        assets.find((a) => typeof a.name === "string" && a.name.toLowerCase().endsWith(".exe"));
      const hasUpdate = Boolean(latestTag) && isNewerVersion(latestTag, activeVersion);
      const nextInfo: ReleaseUpdateInfo = {
        latestTag: latestTag || `v${activeVersion}`,
        releaseName: String(data.name ?? latestTag ?? "Latest Release"),
        body: String(data.body ?? ""),
        htmlUrl: String(data.html_url ?? GITHUB_RELEASES_WEB),
        setupAssetName: String(setupAsset?.name ?? ""),
        setupAssetUrl: String(setupAsset?.browser_download_url ?? ""),
        setupAssetSize: Number(setupAsset?.size ?? 0),
        hasUpdate,
      };
      setUpdateInfo(nextInfo);
      if (hasUpdate) {
        setUpdateBannerDismissed(false);
        if (!silent) setNotice(`Update available: ${nextInfo.latestTag} (current v${activeVersion}).`);
      } else if (!silent) {
        setNotice(`Xinfer v${activeVersion} is up to date (latest: ${nextInfo.latestTag}).`);
      }
    } catch (err) {
      if (!silent) {
        setNotice(`Update check failed: ${String(err)}`);
      }
    } finally {
      setCheckingUpdate(false);
    }
  };

  const installLatestUpdate = async () => {
    if (!updateInfo || updatingApp) return;
    if (!updateInfo.setupAssetUrl || !updateInfo.setupAssetName) {
      try {
        await invoke("open_external_url", { url: updateInfo.htmlUrl });
      } catch {
        window.open(updateInfo.htmlUrl, "_blank", "noopener,noreferrer");
      }
      return;
    }
    setUpdatingApp(true);
    setUpdateStatusText(`Starting download of ${updateInfo.setupAssetName}...`);
    try {
      await invoke("install_release_update", {
        downloadUrl: updateInfo.setupAssetUrl,
        assetName: updateInfo.setupAssetName,
      });
    } catch (err) {
      setUpdatingApp(false);
      setUpdateStatusText(`Update failed: ${String(err)}`);
      setNotice(`Update failed: ${String(err)}`);
    }
  };

  const openReleasePage = async (url: string) => {
    try {
      await invoke("open_external_url", { url });
    } catch {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  };

  useEffect(() => {
    invoke<{
      app_version?: string;
      swap_url: string;
      models_dir: string;
      wcache_dir: string;
      disk_kv_dir: string;
    }>("get_default_paths")
      .then((paths) => {
        if (paths.app_version) setAppVersion(paths.app_version);
        setSwapUrl(paths.swap_url);
        if (paths.models_dir) setScanDir(paths.models_dir);
        if (paths.wcache_dir) setWcacheDir(paths.wcache_dir);
        if (paths.disk_kv_dir) setDiskKvDir(paths.disk_kv_dir);
        void checkForUpdates(true, paths.app_version || "0.6.0");
      })
      .catch(() => {
        // Browser preview fallback when running Vite outside Tauri
        void checkForUpdates(true, "0.6.0");
      });

    let unlisten: (() => void) | undefined;
    listen<{ phase: string; message: string }>("update-status", (event) => {
      const { phase, message } = event.payload;
      setUpdateStatusText(message);
      if (phase === "error") {
        setUpdatingApp(false);
        setNotice(message);
      }
    })
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {
        // Ignore outside Tauri runtime
      });
    return () => {
      if (unlisten) unlisten();
    };
  }, []);

  const refreshAgentMetadata = async (connOverride?: AgentConnectionInfo) => {
    const conn = connOverride ?? (await getAgentConnection());
    setAgentConn(conn);
    if (!conn.agent_url) return;
    try {
      const [mres, cfg] = await Promise.all([
        agentApi.getModels(conn),
        agentApi.getConfig(conn),
      ]);
      setByokModels(mres.byok ?? []);
      setDefaultAgentMode(cfg.execution?.default_mode ?? "container");
      setDefaultWorkspaceDir(cfg.execution?.workspace_dir ?? "");
      if (!conn.running) {
        setAgentConn({ ...conn, running: true, error: null });
      }
    } catch {
      // Agent sidecar might not be running yet
    }
  };

  useEffect(() => {
    void refreshAgentMetadata();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const refreshAll = async () => {
    try {
      const [hwRes, stRes, modRes, taskRes, convRes] = await Promise.all([
        fetch(`${swapUrl}/api/hardware`),
        fetch(`${swapUrl}/swap/status`),
        fetch(`${swapUrl}/swap/models`),
        fetch(`${swapUrl}/api/tasks`),
        fetch(`${swapUrl}/api/converter-status`),
      ]);
      if (hwRes.ok) setHardware(await hwRes.json());
      if (convRes.ok) setConverterEnv(await convRes.json());
      if (stRes.ok) {
        const st: SwapStatus = await stRes.json();
        setStatus(st);
        if (st.active_model && !selectedModel) setSelectedModel(st.active_model);
      }
      if (modRes.ok) {
        const body = await modRes.json();
        const list: SwapModel[] = body.data ?? [];
        setModels(list);
        if (list.length > 0 && !selectedModel) setSelectedModel(list[0].id);
      }
      if (taskRes.ok) {
        const tbody = await taskRes.json();
        setTasks(tbody.tasks ?? []);
      }
      const logRes = await fetch(`${swapUrl}/swap/logs`);
      if (logRes.ok) {
        const lbody = await logRes.json();
        setLogs(lbody.lines ?? []);
      }
      const monRes = await fetch(`${swapUrl}/monitor/snapshot`);
      if (monRes.ok) setMonitor(await monRes.json());
    } catch {
      setStatus(null);
    }
  };

  useEffect(() => {
    void refreshAll();
    const timer = window.setInterval(() => void refreshAll(), 2000);
    return () => window.clearInterval(timer);
  }, [swapUrl]);

  const handleScan = async () => {
    try {
      const res = await fetch(`${swapUrl}/api/scan-models`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory: scanDir }),
      });
      if (!res.ok) throw new Error(await res.text());
      const body = await res.json();
      setScanned(body.artifacts ?? []);
      setNotice(`Found ${(body.artifacts ?? []).length} artifact(s) in ${scanDir}`);
    } catch (err) {
      setNotice(String(err));
    }
  };

  const presetArgsFor = (mode: "dense_16gb" | "moe_16gb_32gb") => {
    const base =
      mode === "dense_16gb"
        ? [
            "--embedding-host",
            "--kv-dtype",
            "nvfp4",
            "--linear-state-dtype",
            "bf16",
            "--max-context",
            "65536",
            "--memory-headroom",
            "256MiB",
            "--prefix-reuse",
          ]
        : [
            "--vram-past-budget",
            "--embedding-host",
            "--kv-dtype",
            "fp8",
            "--max-context",
            "32768",
            "--memory-headroom",
            "256MiB",
            "--spec",
            "auto",
            "--draft-tokens",
            "auto",
            "--ngram-draft-tokens",
            "8",
            "--prefix-reuse",
          ];
    return [
      ...base,
      "--weight-zstd-cache",
      wcacheDir,
      "--disk-kv-path",
      diskKvDir,
      "--disk-kv-capacity",
      "64GiB",
    ];
  };

  const registerModel = async (
    id: string,
    modelPath: string,
    mode: "dense_16gb" | "moe_16gb_32gb",
    uncensored: boolean,
    customArgs?: string[],
  ) => {
    const res = await fetch(`${swapUrl}/swap/models`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id,
        model_path: modelPath,
        preset: mode === "dense_16gb" ? "16GB Blackwell Dense 27B" : "16GB + 32GB MoE Offload",
        uncensored,
        extra_args: customArgs ?? presetArgsFor(mode),
      }),
    });
    if (res.ok) {
      setNotice(`Registered model '${id}' in xinfer-swap`);
      await refreshAll();
    } else {
      setNotice(await res.text());
    }
  };

  const loadModel = async (id: string) => {
    setNotice(`Loading '${id}' via xinfer-swap (previous model unloads first)...`);
    const res = await fetch(`${swapUrl}/swap/load`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model: id }),
    });
    if (res.ok) {
      setSelectedModel(id);
      setNotice(`Model '${id}' is ready`);
    } else {
      setNotice(await res.text());
    }
    await refreshAll();
  };

  const unloadModel = async () => {
    await fetch(`${swapUrl}/swap/unload`, { method: "POST" });
    setNotice("Unloaded active model and released GPU VRAM");
    await refreshAll();
  };

  const removeModel = async (id: string) => {
    await fetch(`${swapUrl}/swap/models/${encodeURIComponent(id)}`, { method: "DELETE" });
    await refreshAll();
  };

  const startTask = async (payload: Record<string, unknown>) => {
    const res = await fetch(`${swapUrl}/api/tasks`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    setNotice(res.ok ? `Started background task: ${body.label}` : body.error?.message ?? "Task error");
    await refreshAll();
  };

  const installExtraArgs = (entry: CatalogEntry) => [
    ...entry.defaultArgs,
    "--weight-zstd-cache",
    wcacheDir,
    "--disk-kv-path",
    diskKvDir,
    "--disk-kv-capacity",
    "64GiB",
  ];

  const presetLabelMap: Record<CatalogEntry["recommendedPreset"], string> = {
    dense_8gb: "8GB Blackwell Dense",
    dense_12gb: "12GB Blackwell Dense",
    dense_16gb: "16GB Blackwell Dense 27B",
    moe_16gb_32gb: "16GB + 32GB MoE Offload",
  };

  const startCatalogInstall = async (entry: CatalogEntry) => {
    if (entry.installKind === "planned") return;
    await startTask({
      kind: "install",
      install_kind: entry.installKind === "ninfer" ? "ninfer" : "convert",
      model_id: entry.id,
      hf_repo: entry.hfRepo,
      output_dir: scanDir,
      recipe: entry.recipe,
      components: entry.components,
      chat_template: entry.chatTemplate ?? "",
      companion_hf_repo: entry.companionHfRepo ?? "",
      companion_role: entry.companionRole ?? "nvidia",
      preset: presetLabelMap[entry.recommendedPreset],
      uncensored: entry.uncensored,
      extra_args: installExtraArgs(entry),
      hf_token: hfToken.trim(),
    });
  };

  const filteredCatalog = useMemo(() => {
    return MODEL_CATALOG.filter((m) => {
      if (filterUncensored === "uncensored" && !m.uncensored) return false;
      if (filterUncensored === "standard" && m.uncensored) return false;
      const tiers = m.vramTiers ?? [m.vramTier];
      if (filterVram === "8gb") return tiers.includes("8gb");
      if (filterVram === "12gb") return tiers.includes("8gb") || tiers.includes("12gb");
      if (filterVram === "16gb") return tiers.includes("16gb");
      return true;
    });
  }, [filterUncensored, filterVram]);

  const copyText = (key: string, value: string) => {
    void navigator.clipboard.writeText(value);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(""), 1500);
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span>XINFER</span>
          <span className="brand-badge">DirectStorage 1.4.0</span>
        </div>

        <div className="hw-strip">
          {hardware && (
            <>
              <span className="pill">
                <Cpu size={14} /> {hardware.gpu.name} ({fmtGiB(hardware.gpu.vram_total_bytes)})
              </span>
              <span className="pill">
                RAM {fmtGiB(hardware.system_ram_available_bytes)} free / {fmtGiB(hardware.system_ram_total_bytes)}
              </span>
              <span className={`pill ${hardware.direct_storage.enabled ? "ok" : "warn"}`}>
                <HardDrive size={14} /> DS14 {hardware.direct_storage.enabled ? "GPU Zstd Ready" : "CPU Fallback"}
              </span>
            </>
          )}
          <span
            className={`pill ${
              status?.state === "ready" ? "ok" : status?.state === "loading" ? "warn" : status ? "" : "danger"
            }`}
          >
            <Server size={14} />{" "}
            {status
              ? status.active_model
                ? `${status.state}: ${status.active_model}`
                : status.state
              : "xinfer-swap offline"}
          </span>
          <button
            className={`btn ${updateInfo?.hasUpdate ? "primary" : ""}`}
            disabled={checkingUpdate || updatingApp}
            onClick={() => {
              if (updateInfo?.hasUpdate && updateBannerDismissed) {
                setUpdateBannerDismissed(false);
              } else {
                void checkForUpdates(false);
              }
            }}
            title={
              updateInfo?.hasUpdate
                ? `New version ${updateInfo.latestTag} available (current v${appVersion})`
                : `Check GitHub Releases for updates (current v${appVersion})`
            }
          >
            {updateInfo?.hasUpdate ? <ArrowUpCircle size={14} /> : <RefreshCw size={14} />}
            {updatingApp
              ? "Updating..."
              : checkingUpdate
                ? "Checking..."
                : updateInfo?.hasUpdate
                  ? `Update ${updateInfo.latestTag}`
                  : `Check Updates · v${appVersion}`}
          </button>
        </div>
      </header>

      <div className="main-layout">
        <aside className="sidebar">
          <button className={`nav-btn ${tab === "models" ? "active" : ""}`} onClick={() => setTab("models")}>
            <HardDrive size={16} /> Models & Swap
          </button>
          <button className={`nav-btn ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>
            <MessageSquare size={16} /> Chat Playground
          </button>
          <button className={`nav-btn ${tab === "telemetry" ? "active" : ""}`} onClick={() => setTab("telemetry")}>
            <Activity size={16} /> Telemetry & Logs
          </button>
          <button className={`nav-btn ${tab === "api" ? "active" : ""}`} onClick={() => setTab("api")}>
            <Terminal size={16} /> Settings &amp; API
          </button>

          <div className="sidebar-footer">
            <div>Swap Proxy: <code>{swapUrl}</code></div>
            <div>Xinfer v{appVersion} by Matt Judge · Apache 2.0</div>
          </div>
        </aside>

        <main className={`content ${tab === "chat" ? "content-chat" : ""}`}>
          {updateInfo?.hasUpdate && !updateBannerDismissed && (
            <div className="card" style={{ borderColor: "rgba(61, 220, 151, 0.55)" }}>
              <div className="card-header" style={{ marginBottom: 6 }}>
                <div className="row">
                  <ArrowUpCircle size={18} color="var(--accent)" />
                  <strong>
                    Update Available: {updateInfo.releaseName} ({updateInfo.latestTag})
                  </strong>
                  <span className="pill ok">Current v{appVersion}</span>
                  {updateInfo.setupAssetSize > 0 && (
                    <span className="pill">{fmtGiB(updateInfo.setupAssetSize)}</span>
                  )}
                </div>
                <div className="row">
                  <button
                    className="btn primary"
                    disabled={updatingApp}
                    onClick={() => void installLatestUpdate()}
                  >
                    <Download size={14} />{" "}
                    {updatingApp
                      ? "Installing..."
                      : updateInfo.setupAssetUrl
                        ? "Update & Restart"
                        : "Open Download"}
                  </button>
                  <button
                    className="btn"
                    disabled={updatingApp}
                    onClick={() => void openReleasePage(updateInfo.htmlUrl)}
                  >
                    <ExternalLink size={14} /> Release Notes
                  </button>
                  {!updatingApp && (
                    <button className="btn" onClick={() => setUpdateBannerDismissed(true)}>
                      Dismiss
                    </button>
                  )}
                </div>
              </div>
              <div className="muted">
                {updateStatusText ||
                  `Downloads ${updateInfo.setupAssetName || "the latest installer"} from GitHub Releases, stops xinfer-swap cleanly, and launches the upgrade automatically.`}
              </div>
            </div>
          )}
          {notice && <div className="pill ok">{notice}</div>}

          {tab === "models" && (
            <>
              <section className="card">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Active Swappable Models ({models.length})</h2>
                    <div className="muted">
                      Switch models with 1 click or let OpenAI/Anthropic API requests swap automatically (llama-swap style).
                    </div>
                  </div>
                  <div className="row">
                    <button className="btn" onClick={() => void refreshAll()}>
                      <RefreshCw size={14} /> Refresh
                    </button>
                    <button
                      className="btn danger"
                      disabled={!status?.active_model}
                      onClick={() => void unloadModel()}
                    >
                      <Square size={14} /> Unload VRAM
                    </button>
                  </div>
                </div>

                {models.length === 0 ? (
                  <div className="muted">
                    No models registered yet. Scan a local folder below or add an artifact path to begin.
                  </div>
                ) : (
                  <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                    {models.map((m) => (
                      <div className="model-row" key={m.id}>
                        <div>
                          <div className="row">
                            <strong>{m.id}</strong>
                            {m.loaded && <span className="pill ok">Loaded</span>}
                            {m.uncensored && <span className="pill warn">Low-Refusal</span>}
                            {m.preset && <span className="pill">{m.preset}</span>}
                          </div>
                          <div className="muted" style={{ marginTop: 4 }}>
                            {m.model_path || m.config_path}
                          </div>
                        </div>
                        <div className="row">
                          <button className="btn primary" onClick={() => void loadModel(m.id)}>
                            <Play size={14} /> {m.loaded ? "Reload" : "Load"}
                          </button>
                          <button className="btn danger" onClick={() => void removeModel(m.id)}>
                            <Trash2 size={14} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <div className="row" style={{ marginTop: 14 }}>
                  <input
                    style={{ width: 190 }}
                    placeholder="Model ID (e.g. qwen3.8-27b)"
                    value={newId}
                    onChange={(e) => setNewId(e.target.value)}
                  />
                  <input
                    style={{ flex: 1, minWidth: 220 }}
                    placeholder="Artifact path (.ninfer)"
                    value={newPath}
                    onChange={(e) => setNewPath(e.target.value)}
                  />
                  <select
                    value={newPreset}
                    onChange={(e) => setNewPreset(e.target.value as "dense_16gb" | "moe_16gb_32gb")}
                  >
                    <option value="dense_16gb">16GB Blackwell Dense 27B</option>
                    <option value="moe_16gb_32gb">16GB + 32GB MoE Offload</option>
                  </select>
                  <label className="row muted" style={{ gap: 4 }}>
                    <input
                      type="checkbox"
                      checked={newUncensored}
                      onChange={(e) => setNewUncensored(e.target.checked)}
                    />
                    Uncensored
                  </label>
                  <button
                    className="btn primary"
                    disabled={!newId.trim() || !newPath.trim()}
                    onClick={() => void registerModel(newId.trim(), newPath.trim(), newPreset, newUncensored)}
                  >
                    Register Model
                  </button>
                </div>
              </section>

              <section className="card">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Scan Local .xinfer / .ninfer Artifacts</h2>
                    <div className="muted">
                      Detects DirectStorage-packed .xinfer v1 models, v3 artifacts, and legacy v2 files needing upgrade.
                    </div>
                  </div>
                  <div className="row">
                    <input style={{ width: 260 }} value={scanDir} onChange={(e) => setScanDir(e.target.value)} />
                    <button className="btn" onClick={() => void handleScan()}>
                      <FolderSearch size={14} /> Scan Folder
                    </button>
                  </div>
                </div>

                {scanned.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                    {scanned.map((art) => (
                      <div className="model-row" key={art.path}>
                        <div>
                          <div className="row">
                            <strong>{art.filename}</strong>
                            <span className="pill">{fmtGiB(art.bytes)}</span>
                            <span className={`pill ${art.valid ? "ok" : "warn"}`}>{art.version}</span>
                            {art.recommended_preset && <span className="pill">{art.recommended_preset}</span>}
                          </div>
                          <div className="muted">{art.error || art.path}</div>
                        </div>
                        <div className="row">
                          {art.valid ? (
                            <button
                              className="btn primary"
                              onClick={() =>
                                void registerModel(
                                  art.model_name || art.filename.replace(/\.(xinfer|ninfer)$/i, ""),
                                  art.path,
                                  art.recommended_preset.includes("MoE") ? "moe_16gb_32gb" : "dense_16gb",
                                  art.filename.toLowerCase().includes("uncensored") ||
                                    art.filename.toLowerCase().includes("abliterated"),
                                  art.extra_args && art.extra_args.length > 0 ? art.extra_args : undefined,
                                )
                              }
                            >
                              Add to Swapper
                            </button>
                          ) : (
                            art.version.startsWith("v2") && (
                              <button
                                className="btn"
                                onClick={() =>
                                  void startTask({
                                    kind: "upgrade_v2",
                                    source: art.path,
                                    output: art.path.replace(/\.ninfer$/i, "_v3.ninfer"),
                                  })
                                }
                              >
                                Upgrade v2 -&gt; v3
                              </button>
                            )
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </section>

              <section className="card">
                <div className="card-header">
                  <div>
                    <h2 className="card-title">Model Catalog (Standard + Community Uncensored)</h2>
                    <div className="muted">
                      1-Click Install downloads via built-in libcurl, auto-bootstraps Python/PyTorch if converting Safetensors, and auto-registers into xinfer-swap.
                    </div>
                  </div>
                  <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                    {(["all", "8gb", "12gb", "16gb"] as const).map((tier) => (
                      <button
                        key={tier}
                        className={`btn ${filterVram === tier ? "primary" : ""}`}
                        onClick={() => setFilterVram(tier)}
                      >
                        {tier === "all" ? "All VRAM" : tier === "8gb" ? "8 GB" : tier === "12gb" ? "12 GB" : "16 GB+"}
                      </button>
                    ))}
                    {(["all", "standard", "uncensored"] as const).map((f) => (
                      <button
                        key={f}
                        className={`btn ${filterUncensored === f ? "primary" : ""}`}
                        onClick={() => setFilterUncensored(f)}
                      >
                        {f === "all" ? "All" : f === "standard" ? "Standard" : "Uncensored"}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="model-row" style={{ marginBottom: 12 }}>
                  <div>
                    <div className="row">
                      <strong>Converter Runtime (for Safetensors / Uncensored models)</strong>
                      <span className={`pill ${converterEnv?.ready ? "ok" : "warn"}`}>
                        {converterEnv?.ready
                          ? converterEnv.cuda_available
                            ? "Ready (CUDA PyTorch)"
                            : "Ready (CPU PyTorch)"
                          : "Not Installed (optional for Ready .ninfer)"}
                      </span>
                    </div>
                    <div className="muted" style={{ marginTop: 4 }}>
                      {converterEnv?.message || "Checking Python + PyTorch converter runtime..."}
                    </div>
                  </div>
                  <div className="row">
                    <input
                      type="password"
                      style={{ width: 170 }}
                      placeholder="Optional HF_TOKEN"
                      value={hfToken}
                      onChange={(e) => setHfToken(e.target.value)}
                    />
                    {!converterEnv?.ready && (
                      <button className="btn primary" onClick={() => void startTask({ kind: "setup_converter" })}>
                        <Download size={14} /> Setup Converter Runtime
                      </button>
                    )}
                  </div>
                </div>

                {tasks.length > 0 && (
                  <div style={{ display: "flex", flexDirection: "column", gap: 8, marginBottom: 14 }}>
                    {tasks.map((t) => (
                      <div className="model-row" style={{ flexDirection: "column", alignItems: "stretch" }} key={t.id}>
                        <div className="row" style={{ justifyContent: "space-between" }}>
                          <div className="row">
                            <strong>{t.label}</strong>
                            <span className="pill">{t.phase || t.kind}</span>
                            <span className={`pill ${t.status === "succeeded" ? "ok" : t.status === "failed" ? "danger" : "warn"}`}>
                              {t.status}
                            </span>
                          </div>
                          <div className="muted">
                            {t.bytes_total ? `${fmtGiB(t.bytes_downloaded)} / ${fmtGiB(t.bytes_total)}` : ""}
                            {t.speed_bytes_per_sec ? ` · ${fmtSpeed(t.speed_bytes_per_sec)}` : ""}
                            {t.progress_percent ? ` · ${t.progress_percent.toFixed(0)}%` : ""}
                          </div>
                        </div>
                        {t.status === "running" && (
                          <div className="progress-track">
                            <div className="progress-fill" style={{ width: `${Math.max(4, t.progress_percent ?? 0)}%` }} />
                          </div>
                        )}
                        <div className="muted" style={{ fontSize: 12 }}>
                          {t.status === "failed"
                            ? t.logs[t.logs.length - 1] || t.current_file || "Failed"
                            : t.current_file || t.logs[t.logs.length - 1] || "Working..."}
                        </div>
                      </div>
                    ))}
                  </div>
                )}

                <div className="disclaimer-box" style={{ marginBottom: 14 }}>
                  <div className="row" style={{ marginBottom: 4 }}>
                    <ShieldAlert size={15} color="#f59e0b" />
                    <strong>Disclaimer — Uncensored / Low-Refusal Models (Pros &amp; Cons)</strong>
                  </div>
                  <div>
                    <strong>Pros:</strong> Fewer false-positive refusals on benign cybersecurity, historical, or creative prompts; local-only privacy; strict system-prompt adherence.{" "}
                    <strong>Cons:</strong> No built-in refusal safety net; ablation edits can slightly reduce complex reasoning/calibration (especially with Q3/Q4 quantization) and raise prompt-injection risk when wired to coding tools or shell agents. Comply with all local laws and upstream model licenses.
                  </div>
                </div>

                <div className="grid-2">
                  {filteredCatalog.map((entry) => {
                    const runningInstall = tasks.some(
                      (t) =>
                        t.status === "running" &&
                        (t.label === `Install ${entry.id}` || t.label === `Download ${entry.id}`)
                    );
                    return (
                    <div className="model-row" style={{ alignItems: "flex-start" }} key={entry.id}>
                      <div>
                        <div className="row">
                          <strong>{entry.name}</strong>
                          <span className="pill">{entry.vramTier === "8gb" ? "8GB+ VRAM" : entry.vramTier === "12gb" ? "12GB+ VRAM" : "16GB+ VRAM"}</span>
                          <span className="pill">{entry.family}</span>
                          <span className="pill">{entry.downloadSize}</span>
                          {entry.installKind === "ninfer" && <span className="pill ok">Ready .xinfer</span>}
                          {entry.installKind === "convert" && <span className="pill">Auto-Convert</span>}
                          {entry.installKind === "advanced" && <span className="pill warn">Manual Edit</span>}
                          {entry.installKind === "planned" && <span className="pill warn">Planned Recipe</span>}
                          {entry.uncensored && <span className="pill warn">Uncensored</span>}
                        </div>
                        <div className="muted" style={{ marginTop: 4 }}>
                          {entry.summary}
                        </div>
                        <div className="muted" style={{ marginTop: 4 }}>
                          <code>{entry.hfRepo}</code> · recipe: <code>{entry.recipe}</code>
                        </div>
                      </div>
                      <div className="row">
                        {entry.installKind === "planned" ? (
                          <button
                            className="btn"
                            disabled
                            title="Awaits small-K Blackwell sm_120 kernels and conversion recipe before 1-click install."
                          >
                            Pending Recipe
                          </button>
                        ) : entry.installKind !== "advanced" ? (
                          <button
                            className="btn primary"
                            disabled={runningInstall}
                            onClick={() => void startCatalogInstall(entry)}
                          >
                            <Download size={14} /> {runningInstall ? "Installing..." : "1-Click Install"}
                          </button>
                        ) : (
                          <button
                            className="btn"
                            onClick={() =>
                              void startTask({
                                kind: "download",
                                hf_repo: entry.hfRepo,
                                output_dir: `${scanDir}\\hf-${entry.id}`,
                                hf_token: hfToken.trim(),
                              })
                            }
                          >
                            <Download size={14} /> Download Files
                          </button>
                        )}
                      </div>
                    </div>
                  );})}
                </div>
              </section>
            </>
          )}

          {tab === "chat" && (
            <ChatPlayground
              swapUrl={swapUrl}
              models={models}
              byokModels={byokModels}
              status={status}
              selectedModel={selectedModel}
              onSelectModel={setSelectedModel}
              onOpenModelsTab={() => setTab("models")}
              onOpenSettingsTab={() => setTab("api")}
              agentConn={agentConn}
              defaultMode={defaultAgentMode}
              defaultWorkspaceDir={defaultWorkspaceDir}
              onWorkspaceUpdated={(dir) => setDefaultWorkspaceDir(dir)}
            />
          )}

          {tab === "telemetry" && (
            <>
              <div className="grid-2">
                <section className="card">
                  <h3 className="card-title">Live Engine Snapshot</h3>
                  <div className="muted" style={{ marginTop: 8 }}>
                    Decode speed: <strong>{monitor?.throughput?.decode_tokens_per_second?.toFixed(1) ?? "—"} tok/s</strong>
                  </div>
                  <div className="muted">
                    Prefill speed: <strong>{monitor?.throughput?.prefill_tokens_per_second?.toFixed(1) ?? "—"} tok/s</strong>
                  </div>
                  <div className="muted">
                    GPU allocations: <strong>{fmtGiB(monitor?.memory?.device_allocated_bytes)}</strong> · Host RAM:{" "}
                    <strong>{fmtGiB(monitor?.memory?.host_allocated_bytes)}</strong>
                  </div>
                </section>

                <section className="card">
                  <h3 className="card-title">DirectStorage 1.4.0 Paths</h3>
                  <div className="muted" style={{ marginTop: 8 }}>
                    Weight Zstd Cache: <code>{wcacheDir}</code>
                  </div>
                  <div className="muted">
                    L3 NVMe Disk KV Cache: <code>{diskKvDir}</code>
                  </div>
                </section>
              </div>

              {tasks.length > 0 && (
                <section className="card">
                  <h3 className="card-title" style={{ marginBottom: 10 }}>
                    Download &amp; Convert Jobs
                  </h3>
                  {tasks.map((t) => (
                    <div key={t.id} style={{ marginBottom: 10 }}>
                      <div className="row">
                        <strong>{t.label}</strong>
                        <span className={`pill ${t.status === "succeeded" ? "ok" : t.status === "failed" ? "danger" : "warn"}`}>
                          {t.status}
                        </span>
                      </div>
                      <pre className="code" style={{ marginTop: 6 }}>
                        {t.logs.slice(-10).join("\n") || "Waiting for output..."}
                      </pre>
                    </div>
                  ))}
                </section>
              )}

              <section className="card">
                <h3 className="card-title" style={{ marginBottom: 10 }}>
                  Active Backend Logs
                </h3>
                <pre className="code" style={{ maxHeight: 360 }}>
                  {logs.join("\n") || "No active xinfer-serve process."}
                </pre>
              </section>
            </>
          )}

          {tab === "api" && (
            <>
              <AgentSettingsPanel
                conn={agentConn}
                onConnUpdated={(nextConn) => {
                  setAgentConn(nextConn);
                  void refreshAgentMetadata(nextConn);
                }}
                onConfigSaved={() => void refreshAgentMetadata()}
                onNotice={(msg) => setNotice(msg)}
              />

              <section className="card">
                <h2 className="card-title">Connect External Clients &amp; OpenAI / Anthropic Endpoints</h2>
              <p className="muted">
                Point any client at the single <code>xinfer-swap</code> address. Sending <code>"model": "&lt;id&gt;"</code>{" "}
                automatically swaps models on your 16 GiB GPU without restarting clients.
              </p>

              <div className="grid-2" style={{ marginTop: 12 }}>
                <div className="card">
                  <div className="card-header">
                    <strong>OpenAI-Compatible Base URL</strong>
                    <button className="btn" onClick={() => copyText("openai", `${swapUrl}/v1`)}>
                      {copiedKey === "openai" ? <Check size={14} /> : <Copy size={14} />} Copy
                    </button>
                  </div>
                  <pre className="code">{`OPENAI_BASE_URL=${swapUrl}/v1\nOPENAI_API_KEY=local-xinfer`}</pre>
                </div>

                <div className="card">
                  <div className="card-header">
                    <strong>Anthropic Messages Base URL</strong>
                    <button className="btn" onClick={() => copyText("anth", swapUrl)}>
                      {copiedKey === "anth" ? <Check size={14} /> : <Copy size={14} />} Copy
                    </button>
                  </div>
                  <pre className="code">{`ANTHROPIC_BASE_URL=${swapUrl}\nANTHROPIC_API_KEY=local-xinfer`}</pre>
                </div>
              </div>

              <div className="grid-2" style={{ marginTop: 12 }}>
                <div className="card">
                  <div className="card-header">
                    <strong>MCP Server Config (Claude Code / Cursor / Antigravity)</strong>
                    <button
                      className="btn"
                      onClick={() =>
                        copyText(
                          "mcp",
                          JSON.stringify(
                            {
                              mcpServers: {
                                xinfer: {
                                  command: "python",
                                  args: ["tools/xinfer_mcp.py", "--url", swapUrl],
                                },
                              },
                            },
                            null,
                            2,
                          ),
                        )
                      }
                    >
                      {copiedKey === "mcp" ? <Check size={14} /> : <Copy size={14} />} Copy JSON
                    </button>
                  </div>
                  <pre className="code">
                    {JSON.stringify(
                      {
                        mcpServers: {
                          xinfer: {
                            command: "python",
                            args: ["tools/xinfer_mcp.py", "--url", swapUrl],
                          },
                        },
                      },
                      null,
                      2,
                    )}
                  </pre>
                </div>

                <div className="card">
                  <div className="card-header">
                    <strong>Agent &amp; API Live Smoke Check</strong>
                    <button
                      className="btn primary"
                      disabled={connectCheckBusy}
                      onClick={() => void runConnectCheck()}
                    >
                      <Play size={14} /> {connectCheckBusy ? "Checking..." : "Run Connect Check"}
                    </button>
                  </div>
                  <div className="muted" style={{ marginBottom: 8 }}>
                    Verifies <code>xinfer-swap</code> reachability and runs a 8-token roundtrip if a model is selected or active.
                  </div>
                  {connectCheckResult && (
                    <pre className="code">{JSON.stringify(connectCheckResult, null, 2)}</pre>
                  )}
                </div>
              </div>

              {hardware?.gpu?.vram_total_bytes && hardware.gpu.vram_total_bytes <= 17 * 1024 ** 3 && (
                <div className="disclaimer-box" style={{ marginTop: 14 }}>
                  <div className="row">
                    <AlertTriangle size={15} color="#f59e0b" />
                    <strong>16 GiB Blackwell Tip:</strong>
                  </div>
                  <div>
                    Keep <code>--embedding-host --kv-dtype nvfp4 --memory-headroom 256MiB</code> on 27B dense models and{" "}
                    <code>--disk-kv-path</code> on MoE models so long contexts stay on NVMe via DirectStorage 1.4.0 instead of filling 32 GiB RAM.
                  </div>
                </div>
              )}
              </section>
            </>
          )}
        </main>
      </div>
    </div>
  );
}
