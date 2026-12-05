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
