export type ModalVramMode = "highvram" | "lowvram" | "novram" | "auto";
export type ModalModelSource = "local_first" | "cloud_direct";

export type ModalGpuProfile = {
  id: string;
  label: string;
  vram_gib: number;
  usd_per_second: number;
  usd_per_hour: number;
  cuda_arch: string;
};

export type ModalSettingsPayload = {
  enabled: boolean;
  lora_enabled?: boolean;
  profile: string;
  environment: string;
  deployment_name: string;
  gpu: string;
  worker_gpu: string;
  web_gpu: string;
  vram_mode: ModalVramMode;
  model_source: ModalModelSource;
  gpu_profiles: ModalGpuProfile[];
  max_concurrency: number;
  monthly_credit_usd: number;
  scaledown_window_seconds: number;
  status_refresh_seconds: number;
  container_start_max_retries: number;
  web_fast: boolean;
  volume_names?: { models: string; loras: string; workflows: string };
};

export type ComfyTaskDefinition = {
  key: string;
  label: string;
  description: string;
  modal_supported: boolean;
  video_engine_supported: boolean;
  local_instances: number[];
  default_instance: number;
};

export type ComfyTaskAllocationValue = number | "modal" | "vast" | "video_engine";

export type ModalConfigResponse = {
  ok: boolean;
  settings: ModalSettingsPayload;
  comfy_task_allocations: Record<string, ComfyTaskAllocationValue>;
  comfy_task_modal_parallel: Record<string, boolean>;
  tasks: ComfyTaskDefinition[];
};

export type ModalLogLine = {
  time?: number;
  source?: string;
  message: string;
  category?: string;
  app_role?: string;
  app_name?: string;
  function_name?: string;
  container_id?: string;
};

export type ModalInstallState = {
  state: string;
  phase?: string;
  phase_label?: string;
  phase_index?: number;
  phase_count?: number;
  message?: string;
  workflow_ids?: string[];
  model_count?: number;
  size_gib?: number;
  size_bytes?: number;
  elapsed_seconds?: number;
  updated_at?: number;
  progress?: {
    mode?: string;
    completed_files?: number;
    total_files?: number;
    completed_bytes?: number;
    total_bytes?: number;
    uploaded_files?: number;
    skipped_files?: number;
    current_label?: string;
    current_item?: string;
    // Local model hashing during the 자산 분석 phase.
    hash_completed_files?: number;
    hash_total_files?: number;
    hash_completed_bytes?: number;
    hash_total_bytes?: number;
  };
  logs?: ModalLogLine[];
};

export type ModalDeploymentState = {
  state: string;
  kind?: string;
  phase?: string;
  message?: string;
  error?: string;
  elapsed_seconds?: number;
  inventory?: ModalCustomNodeInventory;
  logs?: ModalLogLine[];
};

export type ModalLoraOperation = {
  state: string;
  action?: string;
  message?: string;
  elapsed_seconds?: number;
  progress?: {
    completed_files?: number;
    total_files?: number;
    completed_bytes?: number;
    total_bytes?: number;
    uploaded_files?: number;
    skipped_files?: number;
    current_item?: string;
  };
  logs?: ModalLogLine[];
};

export type ModalBillingSummary = {
  metered_cost?: string;
  billed_cost?: string;
  adjustments?: Record<string, string>;
  adjustment_total?: string;
  usage_cost?: string;
  free_allowances?: Record<string, string>;
  free_allowance_total?: string;
  credit_adjustment_total?: string;
  configured_credit?: string;
  remaining_credit_estimate?: string;
  fetched_at?: string;
};

export type ModalBillingResponse = {
  ok?: boolean;
  available: boolean;
  reason?: string;
  error?: string;
  cached?: boolean;
  cache_age_seconds?: number;
  cache_seconds?: number;
  summary?: ModalBillingSummary;
  volume_storage?: {
    model_bytes?: number;
    lora_bytes?: number;
    total_bytes?: number;
  };
};

export type ModalRuntimeStats = {
  available: boolean;
  reason?: string;
  error?: string;
  num_total_runners?: number;
  num_running_inputs?: number;
  backlog?: number;
};

export type ModalWebStatus = {
  available?: boolean;
  deployed?: boolean;
  state?: string;
  reason?: string;
  message?: string;
  error?: string;
  url?: string;
  num_total_runners?: number;
  num_running_inputs?: number;
  backlog?: number;
};

export type ModalAccountInfo = {
  connected: boolean;
  profile: string;
  workspace?: string;
  user?: string;
};

export type ModalDeploySpec = {
  schema_version?: number;
  fingerprint?: string;
  comfy_version?: string;
  comfy_ref?: string;
  runtime_image_ref?: string;
  vram_mode?: string;
  code_sha256?: string;
  manifest_nodes_sha256?: string;
  deployed_at?: string;
  force_custom_nodes?: boolean;
};

export type ModalDeploymentVersion = {
  state: "up_to_date" | "outdated" | "not_deployed" | "unknown";
  reasons: string[];
  expected?: ModalDeploySpec;
  deployed?: ModalDeploySpec | null;
};

export type ModalStatusResponse = {
  ok: boolean;
  connected: boolean;
  account?: ModalAccountInfo;
  deployment_version?: ModalDeploymentVersion;
  sdk_version?: string;
  settings: ModalSettingsPayload;
  auth?: { state?: string; message?: string; profile?: string; url?: string; code?: string; started_at?: number };
  install?: ModalInstallState;
  lora_operation?: ModalLoraOperation;
  deployment?: ModalDeploymentState;
  probe?: { state?: string; message?: string; updated_at?: number };
  autoscaler?: { state?: string; message?: string };
  cost?: {
    worker?: { container_per_hour?: number; gpu_per_hour?: number };
    web?: { container_per_hour?: number; gpu_per_hour?: number };
    combined_container_per_hour?: number;
    estimated_container_hours?: number;
  };
  billing?: ModalBillingResponse;
  runtime?: ModalRuntimeStats | null;
  web?: ModalWebStatus | null;
};

export type ModalSummaryResponse = {
  ok: boolean;
  enabled: boolean;
  lora_enabled?: boolean;
  connected: boolean;
  model_source: ModalModelSource;
  worker_gpu?: string;
  install: ModalInstallState;
  deployment: ModalDeploymentState;
};

export type ModalWorkflowItem = {
  id: string;
  source_name: string;
  model_count: number;
  size_bytes: number;
  size_gib: number;
  sync_state?: "synced" | "different" | "missing" | "invalid";
  remote_error?: string;
  remote_exists?: boolean;
  remote_size?: number;
};

export type ModalRemoteWorkflowsResponse = {
  ok: boolean;
  workflows: ModalWorkflowItem[];
  errors?: { name: string; error: string }[];
  remote_errors?: { name?: string; error?: string }[];
  counts?: Record<string, number>;
  checked_at?: string;
};

export type ModalModelInventoryItem = {
  id: string;
  kind: "model" | "lora";
  path: string;
  size?: number;
  remote_size?: number;
  state: "present" | "missing" | "orphan";
  size_match?: boolean;
};

export type ModalModelInventoryResponse = {
  items: ModalModelInventoryItem[];
  orphans: ModalModelInventoryItem[];
  summary: {
    expected: number;
    present: number;
    missing: number;
    size_mismatch: number;
    orphans: number;
    lora_sync_managed?: number;
    model_bytes: number;
    lora_bytes: number;
  };
  model_source: ModalModelSource;
};

export type ModalCleanupResponse = {
  dry_run: boolean;
  approved_models: string[];
  approved_loras: string[];
  rejected: { path: string; kind: string; reason: string }[];
  deleted: number;
};

export type ModalCustomNodeInventory = {
  manifest_nodes?: string[];
  discovered_nodes?: { name: string; source_type: string; repository?: string; ref?: string; size_bytes?: number; file_count?: number }[];
  skipped?: { name: string; reason: string }[];
  warnings?: string[];
  summary?: {
    manifest?: number;
    git?: number;
    local?: number;
    skipped?: number;
    warning?: number;
    local_bytes?: number;
  };
};

export type ModalCustomNodesResponse = {
  ok: boolean;
  custom_nodes: ModalCustomNodeInventory;
};

export type ModalLoraCatalogItem = {
  key: string;
  category: "bot" | "asset" | "instance" | "style";
  name: string;
  subtitle: string;
  display_name: string;
  display_subtitle: string;
  detail: string;
  file_count: number;
  size_bytes: number;
  sync_state: "unchecked" | "synced" | "update" | "local_only" | "remote_only";
  remote_file_count?: number;
  remote_size_bytes?: number;
  missing_count?: number;
  different_count?: number;
  extra_count?: number;
};

export type ModalLoraCatalogResponse = {
  items: ModalLoraCatalogItem[];
  errors?: { category: string; error: string }[];
  remote_errors?: { error?: string }[];
  counts?: Record<string, number>;
  checked_at?: string;
};

export type ModalRuntimeLogError =
  | string
  | {
      app_name?: string;
      app_role?: string;
      reason?: string;
      error?: string;
    };

export type ModalRuntimeLogsResponse = {
  ok: boolean;
  logs: ModalLogLine[];
  errors?: ModalRuntimeLogError[];
  checked_at?: number;
};

export const modalHeaders = {
  "X-Comfy-Settings": "1",
  "X-Comfy-Settings-Schema": "2",
};

export async function modalRequest<T>(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const response = await fetch(`/api/setting/modal/${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      ...modalHeaders,
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
    },
    body: body === undefined ? undefined : JSON.stringify(body),
    cache: "no-store",
    signal,
  });
  const payload = await response.json().catch(() => null);
  if (response.status === 404 && !payload) {
    throw new Error("실행 중인 설정 서버에 Modal API가 없습니다. 설정 서버를 재시작한 뒤 화면을 새로고침하세요.");
  }
  if (!response.ok || !payload || payload.ok === false) {
    throw new Error(payload?.error || `Modal 요청을 처리하지 못했습니다. (HTTP ${response.status})`);
  }
  return payload as T;
}

export function formatUsd(value: string | number | undefined, digits = 2): string {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return "—";
  return `$${numeric.toFixed(digits)}`;
}

export function formatElapsed(seconds: number | undefined): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) return "0초";
  const rounded = Math.floor(seconds);
  const mins = Math.floor(rounded / 60);
  const secs = rounded % 60;
  return mins > 0 ? `${mins}분 ${secs}초` : `${secs}초`;
}

export function formatLogTime(timestamp: number | undefined): string {
  if (!timestamp) return "";
  return new Date(timestamp * 1000).toLocaleTimeString("ko-KR", { hour12: false });
}

export function formatModalBillingNote(billing: ModalBillingResponse | null | undefined): string {
  if (!billing || billing.available) return "";
  if (billing.reason === "disabled") return "Modal OFF · 원격 계정과 비용을 조회하지 않습니다.";
  if (billing.reason === "account_not_connected") return "Modal 계정 연결 후 비용을 자동 조회합니다.";
  if (billing.reason === "billing_loading") return "비용 조회 중…";
  if (billing.error) return `비용 조회 실패: ${billing.error}`;
  return `Modal ON 및 계정 연결 후 ${billing.cache_seconds ?? 60}초 캐시로 자동 조회합니다.`;
}

export const modalOperationStateLabels: Record<string, string> = {
  running: "진행 중",
  completed: "완료",
  failed: "실패",
};

export const modalBillingFreeAllowanceLabels: Record<string, string> = {
  free_storage: "Volume 무료 저장",
  network_egress_allowance: "무료 네트워크 전송",
};

// Lists the free allowances excluded from 이번 달 사용액, skipping amounts that round to $0.00.
export function formatModalBillingFreeAllowanceNote(summary: ModalBillingSummary | undefined): string {
  const parts = Object.entries(summary?.free_allowances || {})
    .map(([key, value]) => [key, Math.abs(Number(value))] as const)
    .filter(([, amount]) => Number.isFinite(amount) && amount >= 0.01)
    .map(([key, amount]) => `${modalBillingFreeAllowanceLabels[key] || key} ${formatUsd(amount)}`);
  return parts.length ? `${parts.join(" · ")} 제외` : "";
}

export const modalSyncStateLabels: Record<string, string> = {
  synced: "클라우드 설치됨",
  different: "클라우드 내용 다름",
  missing: "클라우드 미설치",
  invalid: "클라우드 오류",
};

// One state → tone mapping for the workflow and LoRA checklists, so equal meanings look the same in both.
export type ModalSyncStateTone = "success" | "attention" | "info" | "cleanup" | "error" | "unknown";

export const modalSyncStateTones: Record<string, ModalSyncStateTone> = {
  synced: "success",
  update: "attention",
  different: "attention",
  local_only: "info",
  missing: "info",
  remote_only: "cleanup",
  invalid: "error",
  unchecked: "unknown",
};

export const modalLoraStateLabels: Record<string, string> = {
  unchecked: "미조회",
  synced: "동기화 완료",
  update: "업데이트 필요",
  local_only: "로컬만",
  remote_only: "원격만",
};

export const modalDeploymentPhaseLabels: Record<string, string> = {
  inventory: "인벤토리 확인",
  worker: "작업 App 배포",
  web: "웹 App 배포",
  shutdown: "웹 App 자동 종료",
  complete: "완료",
};

export const modalAppRoleLabels: Record<string, string> = {
  worker: "작업 App",
  web: "웹 App",
};

export const modalRuntimeLogErrorReasonLabels: Record<string, string> = {
  account_not_connected: "Modal 계정이 연결되지 않아 원격 로그를 불러오지 못했습니다.",
  app_not_deployed: "App이 배포되지 않아 원격 로그가 없습니다.",
  network_unavailable: "Modal 서버에 연결하지 못해 원격 로그를 불러오지 못했습니다.",
  runtime_unavailable: "원격 로그를 불러오지 못했습니다.",
};

// The "최초 앱 배포" label is the 동기화 · 배포 button shown while the 작업 App has never been deployed.
export const modalWorkerNotDeployedLogNotice =
  "작업 App이 아직 배포되지 않았습니다. 동기화 · 배포 탭에서 최초 앱 배포를 실행하세요.";

export type ModalRuntimeLogNotice = { level: "error" | "info"; message: string };

// Classifies one Modal CMD log retrieval result. A stopped 웹 App is the normal state after every deploy, so it
// produces no notice; a never-deployed 작업 App is a muted first-deploy hint; real failures stay errors with detail.
export function classifyModalRuntimeLogError(
  item: ModalRuntimeLogError | null | undefined,
): ModalRuntimeLogNotice | null {
  if (typeof item === "string") return { level: "error", message: item };
  if (!item || typeof item !== "object") return { level: "error", message: "원격 로그를 불러오지 못했습니다." };
  const reason = typeof item.reason === "string" ? item.reason : "";
  const role = typeof item.app_role === "string" ? item.app_role : "";
  if (reason === "app_not_deployed") {
    if (role === "web") return null;
    if (role === "worker") return { level: "info", message: modalWorkerNotDeployedLogNotice };
  }
  const detail = typeof item.error === "string" ? item.error.trim() : "";
  const appName = typeof item.app_name === "string" ? item.app_name : "";
  const target = [role ? modalAppRoleLabels[role] || role : "", appName].filter(Boolean).join(" · ");
  const summary = (reason && modalRuntimeLogErrorReasonLabels[reason]) || reason || detail || "원격 로그를 불러오지 못했습니다.";
  const withDetail = detail && detail !== summary ? `${summary} (${detail})` : summary;
  return { level: "error", message: target ? `[${target}] ${withDetail}` : withDetail };
}

// Notices for a whole response, one line per distinct message.
export function modalRuntimeLogNotices(errors: ModalRuntimeLogError[] | null | undefined): ModalRuntimeLogNotice[] {
  const notices: ModalRuntimeLogNotice[] = [];
  for (const item of errors || []) {
    const notice = classifyModalRuntimeLogError(item);
    if (notice && !notices.some((existing) => existing.message === notice.message)) notices.push(notice);
  }
  return notices;
}
