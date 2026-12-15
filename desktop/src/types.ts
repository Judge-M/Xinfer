export interface HardwareSnapshot {
  system_ram_total_bytes: number;
  system_ram_available_bytes: number;
  profile_hint: string;
  gpu: {
    name: string;
    compute_capability?: string;
    vram_total_bytes: number;
    vram_free_bytes: number;
  };
  direct_storage: {
    enabled: boolean;
    sdk_version?: number;
    zstd_gpu_supported?: boolean;
    zstd_shader_fallback?: boolean;
    zstd_cpu_fallback?: boolean;
  };
}

export interface SwapStatus {
  state: "idle" | "loading" | "ready" | "stopping" | "error";
  active_model: string;
  loading_model: string;
  backend_port: number;
  active_requests: number;
  idle_seconds?: number;
  last_error: string;
  ttl_seconds: number;
  models_dir: string;
  wcache_dir: string;
  disk_kv_dir: string;
}

export interface SwapModel {
  id: string;
  loaded: boolean;
  model_path: string;
  config_path: string;
  preset: string;
  uncensored: boolean;
  aliases: string[];
  extra_args: string[];
  ttl_seconds: number;
}

export interface ScannedArtifact {
  filename: string;
  path: string;
  bytes: number;
  version: string;
  format?: string;
  model_name: string;
  architecture: string;
  components: string[];
  recommended_preset: string;
  extra_args?: string[];
  compatible_16gb: boolean;
  valid: boolean;
  error: string;
}

export interface ConverterEnvStatus {
  python_found: boolean;
  ready: boolean;
  cuda_available: boolean;
  in_xinfer_venv: boolean;
  python_executable: string;
  venv_dir: string;
  message: string;
}

export interface BackgroundTask {
  id: string;
  kind: string;
  label: string;
  status: "running" | "succeeded" | "failed";
  phase?: string;
  exit_code: number;
  progress_percent?: number;
  bytes_downloaded?: number;
  bytes_total?: number;
  files_done?: number;
  files_total?: number;
  speed_bytes_per_sec?: number;
  current_file?: string;
  registered_model_id?: string;
  logs: string[];
}

export interface MonitorSnapshot {
  throughput?: {
    decode_tokens_per_second?: number;
    prefill_tokens_per_second?: number;
  };
  requests?: {
    active?: number;
    queued?: number;
    completed?: number;
  };
  memory?: {
    device_allocated_bytes?: number;
    host_allocated_bytes?: number;
  };
}

export interface ChatImageAttachment {
  id: string;
  name: string;
  mimeType: string;
  dataUrl: string;
}

export interface ChatFileAttachment {
  id: string;
  name: string;
  size: number;
  content: string;
}

export interface ChatTimings {
  promptTokens?: number;
  cachedTokens?: number;
  completionTokens?: number;
  promptPerSecond?: number;
  decodePerSecond?: number;
  draftTokens?: number;
  acceptedTokens?: number;
  elapsedMs?: number;
}

export interface ChatMessage {
  id?: string;
  role: "system" | "user" | "assistant";
  content: string;
  reasoning?: string;
  thinkingDurationMs?: number;
  images?: ChatImageAttachment[];
  files?: ChatFileAttachment[];
  model?: string;
  createdAt?: number;
  timings?: ChatTimings;
  rating?: "up" | "down" | null;
  error?: boolean;
}

export type ThinkingMode = "model" | "on" | "off";

export interface ChatGenerationParams {
  thinking: ThinkingMode;
  reasoningEffort: "model" | "none" | "minimal" | "low" | "medium" | "high" | "max";
  useCustomSampling: boolean;
  temperature: number;
  topP: number;
  topK: number;
  minP: number;
  maxTokens: number;
  seed: string;
}

export interface ChatSession {
  id: string;
  title: string;
  pinned?: boolean;
  createdAt: number;
  updatedAt: number;
  modelId: string;
  systemPrompt: string;
  params: ChatGenerationParams;
  messages: ChatMessage[];
}

export type ExecutionMode = "container" | "local";
export type ObsidianPolicy = "disabled" | "read_only" | "inbox_only";
export type ModelProviderKind = "xinfer" | "openai" | "anthropic" | "gemini" | "custom";

export interface AgentConnectionInfo {
  agent_url: string;
  agent_token: string;
  running: boolean;
  python_path?: string | null;
  tools_dir?: string | null;
  error?: string | null;
}

export interface ByokProviderConfig {
  enabled: boolean;
  api_key: string;
  has_key?: boolean;
  base_url: string;
  models: string[];
}

export interface ByokModelOption {
  id: string;
  provider: Exclude<ModelProviderKind, "xinfer">;
  model: string;
  base_url: string;
}

export interface McpServerConfig {
  id: string;
  name: string;
  enabled: boolean;
  transport: "stdio" | "sse" | "http" | "streamable_http";
  command: string;
  args: string[];
  url: string;
  headers: Record<string, string>;
  env: Record<string, string>;
  container_safe?: boolean;
}

export interface McpPreset {
  id: string;
  name: string;
  description: string;
  transport: "stdio" | "sse" | "http" | "streamable_http";
  url: string;
  command: string;
  args: string[];
  env: Record<string, string>;
  docs_url?: string;
}

export interface AgentConfigSnapshot {
  execution: {
    default_mode: ExecutionMode;
    workspace_dir: string;
    docker_image: string;
  };
  byok_providers: Record<"openai" | "anthropic" | "gemini" | "custom", ByokProviderConfig>;
  obsidian: {
    vault_path: string;
    policy: ObsidianPolicy;
  };
  mcp_servers: McpServerConfig[];
}

export interface DockerStatus {
  docker_installed: boolean;
  docker_running: boolean;
  server_version?: string;
  image_ready: boolean;
  image_name: string;
  building: boolean;
  last_build_output?: string;
  active_container?: string | null;
  active_workspace?: string | null;
  error?: string;
}

export interface MemoryFact {
  id: number;
  category: string;
  tags: string;
  content: string;
  source_thread_id?: string;
  created_at: number;
  updated_at?: number;
}

export interface MemoryOverview {
  stats: {
    memory_dir: string;
    scratchpad_path: string;
    scratchpad_bytes: number;
    scratchpad_cap_bytes: number;
    db_path: string;
    db_bytes: number;
    total_facts: number;
    categories: Array<{ category: string; count: number }>;
  };
  scratchpad: string;
  recent: MemoryFact[];
}

export interface ObsidianStatus {
  vault_path: string;
  vault_exists: boolean;
  policy: ObsidianPolicy;
  inbox_folder: string;
  note_count: number;
  inbox_note_count: number;
  qmd_installed: boolean;
  qmd_path: string;
  qmd_index: string;
  qmd_status: string;
}

export interface AgentThreadRecord {
  id: string;
  title: string;
  pinned?: boolean;
  provider: ModelProviderKind;
  modelId: string;
  mode: ExecutionMode;
  workspaceDir: string;
  systemPrompt: string;
  params: ChatGenerationParams;
  messages: ChatMessage[];
  createdAt: number;
  updatedAt: number;
}
