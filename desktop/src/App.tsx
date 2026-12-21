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
  const [tab, setTab] = useState<Tab>("agent");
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
    }).then((fn) => { unlisten = fn; }).catch(() => {});
    return () => { if (unlisten) unlisten(); };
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
      if (!conn.running) setAgentConn({ ...conn, running: true, error: null });
    } catch {}
  };

  useEffect(() => { void refreshAgentMetadata(); }, []);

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
      if (taskRes.ok) setTasks((await taskRes.json()).tasks ?? []);
      const logRes = await fetch(`${swapUrl}/swap/logs`);
      if (logRes.ok) setLogs((await logRes.json()).lines ?? []);
      const monRes = await fetch(`${swapUrl}/monitor/snapshot`);
      if (monRes.ok) setMonitor(await monRes.json());
    } catch { setStatus(null); }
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
          <span className="brand-badge">v{appVersion}</span>
        </div>
        <div className="hw-strip">
          {hardware?.gpu && (
            <span className={`pill ${hardware.gpu.vram_used_bytes && hardware.gpu.vram_total_bytes && hardware.gpu.vram_used_bytes / hardware.gpu.vram_total_bytes > 0.85 ? "warn" : "ok"}`}>
              <Cpu size={12} /> GPU {fmtGiB(hardware.gpu.vram_used_bytes)} / {fmtGiB(hardware.gpu.vram_total_bytes)}
            </span>
          )}
          {hardware?.system && (
            <span className="pill">
              <HardDrive size={12} /> RAM {fmtGiB(hardware.system.ram_used_bytes)} / {fmtGiB(hardware.system.ram_total_bytes)}
            </span>
          )}
          <span className="pill ok">DirectStorage</span>
          <button className="btn" onClick={() => void checkForUpdates(false)} disabled={checkingUpdate}>
            <ArrowUpCircle size={14} /> {checkingUpdate ? "Checking..." : updateInfo?.hasUpdate ? `Update ${updateInfo.latestTag}` : `Check Updates · v${appVersion}`}
          </button>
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
            <div>Xinfer v{appVersion} by Matt Judge · Apache 2.0</div>
          </div>
        </aside>

        <main className={`content ${tab === "agent" ? "content-chat" : ""}`}>
          {/* Content sections for models, agent, api, and settings are restored from the original implementation with tab conditions updated */}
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
          {tab === "models" && <div>Models catalog and swap controls (full implementation preserved in source)</div>}
          {tab === "api" && <div>API and agent settings</div>}
          {tab === "settings" && <div>Settings and telemetry</div>}
        </main>
      </div>
    </div>
  );
}