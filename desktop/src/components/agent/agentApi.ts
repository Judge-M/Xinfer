import { invoke } from "@tauri-apps/api/core";
import type {
  AgentConfigSnapshot,
  AgentConnectionInfo,
  AgentThreadRecord,
  ByokModelOption,
  DockerStatus,
  McpPreset,
  McpServerConfig,
  MemoryOverview,
  ObsidianStatus,
  SwapModel,
} from "../../types";

export async function getAgentConnection(): Promise<AgentConnectionInfo> {
  try {
    return await invoke<AgentConnectionInfo>("get_agent_info");
  } catch {
    return {
      agent_url: "http://127.0.0.1:8090",
      agent_token: "",
      running: false,
      error: "Running outside Tauri runtime; start host agent server manually on 127.0.0.1:8090.",
    };
  }
}

export async function setupAgentPythonEnv(): Promise<AgentConnectionInfo> {
  return invoke<AgentConnectionInfo>("setup_agent_env");
}

export async function restartAgentServer(): Promise<AgentConnectionInfo> {
  return invoke<AgentConnectionInfo>("restart_agent_server");
}

export async function pickNativeFolder(initialDir?: string, title?: string): Promise<string | null> {
  try {
    return await invoke<string | null>("pick_folder", {
      initialDir: initialDir || null,
      title: title || null,
    });
  } catch {
    return null;
  }
}

export function authHeaders(token: string, extra?: Record<string, string>): Record<string, string> {
  return {
    ...(token ? { Authorization: `Bearer ${token}` } : {}),
    ...(extra ?? {}),
  };
}

async function agentJson<T>(
  conn: AgentConnectionInfo,
  path: string,
  init?: RequestInit,
): Promise<T> {
  const res = await fetch(`${conn.agent_url}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...authHeaders(conn.agent_token),
      ...(init?.headers as Record<string, string> | undefined),
    },
  });
  if (!res.ok) {
    const txt = await res.text();
    throw new Error(txt || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const agentApi = {
  health: (conn: AgentConnectionInfo) => agentJson<{ ok: boolean }>(conn, "/health"),
  getConfig: (conn: AgentConnectionInfo) =>
    agentJson<{ config: AgentConfigSnapshot }>(conn, "/api/config").then((r) => r.config),
  updateConfig: (conn: AgentConnectionInfo, patch: Record<string, unknown>) =>
    agentJson<{ config: AgentConfigSnapshot }>(conn, "/api/config", {
      method: "PUT",
      body: JSON.stringify(patch),
    }).then((r) => r.config),
  getModels: (conn: AgentConnectionInfo) =>
    agentJson<{ local: SwapModel[]; byok: ByokModelOption[] }>(conn, "/api/models"),
  listThreads: (conn: AgentConnectionInfo) =>
    agentJson<{ threads: AgentThreadRecord[] }>(conn, "/api/threads").then((r) => r.threads),
  upsertThread: (conn: AgentConnectionInfo, thread: Partial<AgentThreadRecord> & { id: string }) =>
    agentJson<{ thread: AgentThreadRecord }>(conn, `/api/threads/${encodeURIComponent(thread.id)}`, {
      method: "PUT",
      body: JSON.stringify(thread),
    }).then((r) => r.thread),
  deleteThread: (conn: AgentConnectionInfo, id: string) =>
    agentJson<{ deleted: boolean }>(conn, `/api/threads/${encodeURIComponent(id)}`, {
      method: "DELETE",
    }),
  migrateLegacyChats: (conn: AgentConnectionInfo, sessions: unknown[]) =>
    agentJson<{ imported: number }>(conn, "/api/migrate-legacy-chats", {
      method: "POST",
      body: JSON.stringify({ sessions }),
    }),
  dockerStatus: (conn: AgentConnectionInfo) => agentJson<DockerStatus>(conn, "/api/docker/status"),
  dockerBuild: (conn: AgentConnectionInfo) =>
    agentJson<{ ok: boolean; exit_code?: number; output?: string }>(conn, "/api/docker/build", {
      method: "POST",
    }),
  getMemory: (conn: AgentConnectionInfo) => agentJson<MemoryOverview>(conn, "/api/memory"),
  updateScratchpad: (conn: AgentConnectionInfo, content: string, mode: "replace" | "append" = "replace") =>
    agentJson<{ scratchpad: string; bytes_used: number; cap_bytes: number; truncated: boolean }>(
      conn,
      "/api/memory/scratchpad",
      { method: "PUT", body: JSON.stringify({ content, mode }) },
    ),
  addMemoryFact: (conn: AgentConnectionInfo, content: string, category = "general", tags = "") =>
    agentJson<{ saved: unknown }>(conn, "/api/memory/facts", {
      method: "POST",
      body: JSON.stringify({ content, category, tags }),
    }),
  deleteMemoryFact: (conn: AgentConnectionInfo, id: number) =>
    agentJson<{ deleted: boolean }>(conn, `/api/memory/facts/${id}`, { method: "DELETE" }),
  obsidianStatus: (conn: AgentConnectionInfo) => agentJson<ObsidianStatus>(conn, "/api/obsidian/status"),
  obsidianReindex: (conn: AgentConnectionInfo, embed = false) =>
    agentJson<Record<string, unknown>>(conn, "/api/obsidian/reindex", {
      method: "POST",
      body: JSON.stringify({ embed }),
    }),
  obsidianSearch: (conn: AgentConnectionInfo, query: string) =>
    agentJson<{ engine: string; results: Array<{ path: string; title: string; score: number; snippet: string }> }>(
      conn,
      `/api/obsidian/search?q=${encodeURIComponent(query)}&limit=8`,
    ),
  mcpPresets: (conn: AgentConnectionInfo) =>
    agentJson<{ presets: McpPreset[] }>(conn, "/api/mcp/presets").then((r) => r.presets),
  mcpTest: (conn: AgentConnectionInfo, entry: McpServerConfig) =>
    agentJson<{ ok: boolean; detail: string }>(conn, "/api/mcp/test", {
      method: "POST",
      body: JSON.stringify(entry),
    }),
};
