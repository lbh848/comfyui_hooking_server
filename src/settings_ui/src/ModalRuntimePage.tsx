import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import {
  ChevronDown,
  ChevronRight,
  Copy,
  ExternalLink,
  Link2,
  LogOut,
  Play,
  RefreshCw,
  Search,
  Square,
  Terminal,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import { Badge, Empty, Modal, Panel, SettingsTabs, Toggle } from "./components";
import { bytes } from "./formatBytes";
import { usePageVisible } from "./ModalWorkspace";
import {
  formatElapsed,
  formatLogTime,
  formatModalBillingFreeAllowanceNote,
  formatModalBillingNote,
  formatUsd,
  modalDeploymentPhaseLabels,
  modalLoraStateLabels,
  modalOperationStateLabels,
  modalRequest,
  modalRuntimeLogNotices,
  modalSyncStateLabels,
  modalSyncStateTones,
  type ModalBillingResponse,
  type ModalCleanupResponse,
  type ModalConfigResponse,
  type ModalCustomNodeInventory,
  type ModalCustomNodesResponse,
  type ModalDeploymentState,
  type ModalGpuProfile,
  type ModalInstallState,
  type ModalLogLine,
  type ModalLoraCatalogItem,
  type ModalLoraCatalogResponse,
  type ModalLoraOperation,
  type ModalModelInventoryResponse,
  type ModalModelSource,
  type ModalRemoteWorkflowsResponse,
  type ModalRuntimeLogNotice,
  type ModalRuntimeLogsResponse,
  type ModalSettingsPayload,
  type ModalStatusResponse,
  type ModalSyncStateTone,
  type ModalVramMode,
  type ModalWorkflowItem,
} from "./modalRuntime";
import { diffPatch, useWorkflowAutosave } from "./useWorkflowAutosave";
import {
  resolveWorkflowGroups,
  savedWorkflowGroups,
  workflowGroupLabel,
  workflowGroupsInTab,
  workflowRequest,
  workflowTabsForItem,
  type WorkflowCatalog,
  type WorkflowGroup,
  type WorkflowGroupsResponse,
  type WorkflowItem,
} from "./workflowCatalog";
import { workflowTabs, type WorkflowTab } from "./WorkflowInstallShortcut";
import "./modal-runtime.css";

type TabId = "runtime" | "sync" | "loras";
type LogFilter = "all" | "web" | "jobs" | "sync" | "diagnostic";
type LoraCategoryTab = "bot" | "asset" | "style" | "instance";
type LoraStateFilter = "all" | "synced" | "update" | "local_only" | "remote_only";

type EditableModalSettings = {
  enabled: boolean;
  lora_enabled: boolean;
  profile: string;
  environment: string;
  deployment_name: string;
  worker_gpu: string;
  web_gpu: string;
  vram_mode: ModalVramMode;
  model_source: ModalModelSource;
  max_concurrency: string;
  monthly_credit_usd: string;
  scaledown_window_seconds: string;
  status_refresh_seconds: string;
  container_start_max_retries: string;
  web_fast: boolean;
};

type ModalNameField = "profile" | "environment" | "deployment_name";

// Switches save on their own even when another field is invalid, so Modal can always be turned off.
const modalToggleSettings = ["enabled", "lora_enabled", "web_fast"] as const;
type ModalToggleSetting = (typeof modalToggleSettings)[number];

function pickToggleSettings(patch: Partial<EditableModalSettings>): Partial<EditableModalSettings> {
  const toggles: Partial<EditableModalSettings> = {};
  for (const key of modalToggleSettings) {
    if (patch[key] !== undefined) toggles[key] = patch[key];
  }
  return toggles;
}

// Saving one of these changes which account, App, or deployed configuration the runtime, ComfyUI 웹, and deploy
// version describe, so the status refresh after the save re-checks the runtime instead of keeping the last snapshot.
const runtimeAffectingModalSettings: readonly (keyof EditableModalSettings)[] = [
  "enabled",
  "profile",
  "environment",
  "deployment_name",
  "vram_mode",
  "web_fast",
  "web_gpu",
  "worker_gpu",
];

function changesRuntimeStatus(patch: Partial<EditableModalSettings>): boolean {
  return runtimeAffectingModalSettings.some((key) => patch[key] !== undefined);
}

const modalConfigKeys: Record<keyof EditableModalSettings, string> = {
  enabled: "modal_enabled",
  lora_enabled: "modal_lora_enabled",
  profile: "modal_profile",
  environment: "modal_environment",
  deployment_name: "modal_deployment_name",
  worker_gpu: "modal_worker_gpu",
  web_gpu: "modal_web_gpu",
  vram_mode: "modal_vram_mode",
  model_source: "modal_model_source",
  max_concurrency: "modal_max_concurrency",
  monthly_credit_usd: "modal_monthly_credit_usd",
  scaledown_window_seconds: "modal_scaledown_window_seconds",
  status_refresh_seconds: "modal_status_refresh_seconds",
  container_start_max_retries: "modal_container_start_max_retries",
  web_fast: "modal_web_fast",
};

const numericModalSettings = new Set<keyof EditableModalSettings>([
  "max_concurrency",
  "monthly_credit_usd",
  "scaledown_window_seconds",
  "status_refresh_seconds",
  "container_start_max_retries",
]);

// Converts changed draft fields into the config request body; the server also updates the legacy modal_gpu key.
function toConfigPatch(patch: Partial<EditableModalSettings>): Record<string, unknown> {
  return Object.fromEntries(
    (Object.entries(patch) as [keyof EditableModalSettings, EditableModalSettings[keyof EditableModalSettings]][]).map(
      ([key, value]) => [
        modalConfigKeys[key],
        typeof value !== "string" ? value : numericModalSettings.has(key) ? Number(value) : value.trim(),
      ],
    ),
  );
}

const fallbackGpuProfiles: ModalGpuProfile[] = [
  { id: "L4", label: "L4", vram_gib: 24, usd_per_second: 0.000222, usd_per_hour: 0.7992, cuda_arch: "8.9" },
  { id: "A10", label: "A10", vram_gib: 24, usd_per_second: 0.000306, usd_per_hour: 1.1016, cuda_arch: "8.6" },
  { id: "L40S", label: "L40S", vram_gib: 48, usd_per_second: 0.000542, usd_per_hour: 1.9512, cuda_arch: "8.9" },
  { id: "A100-40GB", label: "A100 40GB", vram_gib: 40, usd_per_second: 0.000583, usd_per_hour: 2.0988, cuda_arch: "8.0" },
  { id: "RTX-PRO-6000", label: "RTX PRO 6000", vram_gib: 96, usd_per_second: 0.000842, usd_per_hour: 3.0312, cuda_arch: "12.0" },
];

const deployPhaseOrder = ["inventory", "worker", "web", "shutdown", "complete"] as const;

function toEditable(settings: ModalSettingsPayload): EditableModalSettings {
  return {
    enabled: Boolean(settings.enabled),
    lora_enabled: Boolean(settings.lora_enabled),
    profile: settings.profile || "soya-comfy",
    environment: settings.environment || "main",
    deployment_name: settings.deployment_name || "soya-comfy-worker",
    worker_gpu: settings.worker_gpu || "L4",
    web_gpu: settings.web_gpu || "L4",
    vram_mode: settings.vram_mode || "highvram",
    model_source: settings.model_source || "local_first",
    max_concurrency: String(settings.max_concurrency ?? 2),
    monthly_credit_usd: String(settings.monthly_credit_usd ?? 30),
    scaledown_window_seconds: String(settings.scaledown_window_seconds ?? 15),
    status_refresh_seconds: String(settings.status_refresh_seconds ?? 5),
    container_start_max_retries: String(settings.container_start_max_retries ?? 2),
    web_fast: Boolean(settings.web_fast),
  };
}

function validateSettings(draft: EditableModalSettings): string {
  const namePattern = /^[A-Za-z0-9][A-Za-z0-9._-]{0,62}$/;
  if (!namePattern.test(draft.profile.trim())) {
    return "Modal 계정 프로필은 영문자·숫자로 시작하는 1~63자의 영문자, 숫자, 점, 밑줄, 하이픈만 허용합니다.";
  }
  if (!namePattern.test(draft.environment.trim())) {
    return "환경 이름은 영문자·숫자로 시작하는 1~63자의 영문자, 숫자, 점, 밑줄, 하이픈만 허용합니다.";
  }
  if (!namePattern.test(draft.deployment_name.trim())) {
    return "App 이름은 영문자·숫자로 시작하는 1~63자의 영문자, 숫자, 점, 밑줄, 하이픈만 허용합니다.";
  }
  const credit = Number(draft.monthly_credit_usd);
  if (!Number.isFinite(credit) || credit <= 0 || credit > 100000) {
    return "월간 무료 크레딧 기준은 0보다 크고 100,000 이하의 숫자로 입력하세요.";
  }
  const scaledown = Number(draft.scaledown_window_seconds);
  if (!Number.isInteger(scaledown) || scaledown < 2 || scaledown > 1200) {
    return "유휴 자동 종료(초)는 2~1200 사이의 정수로 입력하세요.";
  }
  const concurrency = Number(draft.max_concurrency);
  if (!Number.isInteger(concurrency) || concurrency < 1 || concurrency > 10) {
    return "최대 병렬 GPU 워커는 1~10 사이의 정수로 입력하세요.";
  }
  const retries = Number(draft.container_start_max_retries);
  if (!Number.isInteger(retries) || retries < 0 || retries > 10) {
    return "컨테이너 시작 재시도 횟수는 0~10 사이의 정수로 입력하세요.";
  }
  const refresh = Number(draft.status_refresh_seconds);
  if (!Number.isInteger(refresh) || refresh < 2 || refresh > 60) {
    return "상태 갱신 주기는 2~60 사이의 정수로 입력하세요.";
  }
  return "";
}

function logMatchesFilter(entry: ModalLogLine, filter: LogFilter): boolean {
  if (filter === "all") return true;
  const category = (entry.category || "").toLowerCase();
  const role = (entry.app_role || "").toLowerCase();
  const fn = (entry.function_name || "").toLowerCase();
  if (filter === "web") return role === "web" || category === "web" || fn.includes("web");
  if (filter === "jobs") return category === "jobs" || role === "worker" || fn.includes("generate") || fn.includes("comfyworker");
  if (filter === "sync") return category === "sync" || category === "deployment" || fn.includes("sync") || fn.includes("deploy") || fn.includes("install");
  if (filter === "diagnostic") return category === "diagnostic" || fn.includes("probe");
  return true;
}

const syncStateBadgeTones: Record<ModalSyncStateTone, "green" | "rose" | "neutral" | "lavender"> = {
  success: "green",
  attention: "rose",
  info: "lavender",
  cleanup: "neutral",
  error: "neutral",
  unknown: "neutral",
};

// Workflow and LoRA checklist state. Each meaning has its own tone; the label always states it in text.
function SyncStateBadge({ state, label }: { state: string; label: string }) {
  const tone = modalSyncStateTones[state] || "unknown";
  return (
    <Badge tone={syncStateBadgeTones[tone]} className={`modal-state-badge is-${tone}`}>
      {label}
    </Badge>
  );
}

// Shared by the LoRA, workflow sync, and deploy panels: the bar animates only while running without a value, is full once completed, and
// stops where it reached on failure. The badge states the result in text, not color alone.
function OperationStateBadge({ state }: { state?: string }) {
  const label = state ? modalOperationStateLabels[state] : "";
  if (!label) return null;
  return <Badge tone={state === "completed" ? "green" : state === "failed" ? "rose" : "lavender"}>{label}</Badge>;
}

function OperationProgress({ label, state, max, value }: { label: string; state?: string; max: number; value?: number }) {
  const shownValue = state === "completed" ? max : state === "running" ? value : value ?? 0;
  return (
    <progress
      className="install-progress"
      role="progressbar"
      aria-label={label}
      aria-valuetext={state && state !== "running" ? modalOperationStateLabels[state] : undefined}
      max={max}
      value={shownValue}
    />
  );
}

function percentOf(done: number, total: number): number {
  return total > 0 ? Math.min(100, Math.floor((done / total) * 100)) : 0;
}

// Workflow sync progress. Hashing reports real byte progress; Modal's batch upload reports nothing until a batch
// commits, so the upload bar moves without a value and the text states what is known. Completed/failed use the
// shared OperationProgress treatment.
function InstallProgressBox({ install }: { install: ModalInstallState }) {
  const progress = install.progress || {};
  const running = install.state === "running";
  const hashTotalBytes = progress.hash_total_bytes || 0;
  // A sync that fails while hashing keeps the bar where hashing stopped.
  const hashing =
    (running || install.state === "failed") && install.phase === "assets" && hashTotalBytes > 0;
  const uploading = running && install.phase === "upload";
  const totalFiles = progress.total_files || 0;
  const completedFiles = progress.completed_files || 0;
  const totalBytes = progress.total_bytes || 0;
  const completedBytes = progress.completed_bytes || 0;
  const max = hashing ? hashTotalBytes : Math.max(1, totalBytes);
  const value = hashing ? progress.hash_completed_bytes || 0 : running ? undefined : completedBytes;
  const step = [install.phase_label, progress.current_label].filter(Boolean).join(" · ");
  const updatedSecondsAgo = install.updated_at ? Math.max(0, Math.round(Date.now() / 1000 - install.updated_at)) : null;
  return (
    <div className="modal-progress-box">
      <div className="modal-progress-head">
        <strong>{install.message || "동기화 진행"}</strong>
        <span className="modal-progress-meta">
          <OperationStateBadge state={install.state} />
          {formatElapsed(install.elapsed_seconds)}
        </span>
      </div>
      <OperationProgress label="Modal 동기화 진행" state={install.state} max={max} value={value} />
      <div className="modal-progress-details">
        {step && (
          <p className="field-help">
            단계: {step}
            {progress.current_item ? ` · ${progress.current_item}` : ""}
          </p>
        )}
        {hashing ? (
          <p className="field-help">
            해시 확인 {progress.hash_completed_files || 0}/{progress.hash_total_files || 0}개 ·{" "}
            {bytes(progress.hash_completed_bytes || 0)} / {bytes(hashTotalBytes)} (
            {percentOf(progress.hash_completed_bytes || 0, hashTotalBytes)}%)
          </p>
        ) : totalFiles > 0 ? (
          <p className="field-help">
            파일 {completedFiles}/{totalFiles}개 · {bytes(completedBytes)} / {bytes(totalBytes)} (
            {percentOf(completedBytes, totalBytes)}%)
          </p>
        ) : null}
        {uploading && (
          <p className="field-help">
            {progress.current_label || "파일"} 업로드 중 · 남은 {Math.max(0, totalFiles - completedFiles)}개 파일 ·{" "}
            {bytes(Math.max(0, totalBytes - completedBytes))} · Modal 전송 완료 시 갱신됩니다
          </p>
        )}
        {running && updatedSecondsAgo !== null && (
          <p className="field-help">마지막 갱신 {updatedSecondsAgo}초 전</p>
        )}
      </div>
      {install.logs && install.logs.length > 0 && (
        <div className="install-console">
          <div className="install-console-output" role="log" aria-label="동기화 로그" tabIndex={0}>
            {install.logs.map((line, idx) => (
              <p key={`${line.time ?? 0}-${idx}`}>{line.message}</p>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export function ModalRuntimePage({ notify }: { notify: (message: string) => void }) {
  const pageVisible = usePageVisible();
  const [tab, setTab] = useState<TabId>("runtime");
  const [status, setStatus] = useState<ModalStatusResponse | null>(null);
  const [draft, setDraft] = useState<EditableModalSettings | null>(null);
  const [savedSettings, setSavedSettings] = useState<EditableModalSettings | null>(null);
  // Toggles save without the debounce; name fields wait until editing ends (blur or Enter).
  const [saveImmediately, setSaveImmediately] = useState(false);
  const [nameFieldEditing, setNameFieldEditing] = useState(false);
  const nameFieldOriginal = useRef("");
  const [savingPatch, setSavingPatch] = useState<Partial<EditableModalSettings> | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState("");
  const enabledToggleSaving = savingPatch?.enabled !== undefined;
  const loraToggleSaving = savingPatch?.lora_enabled !== undefined;

  // Billing amounts always come from status; the manual refresh (?refresh=1&volumes=1) only adds volume storage.
  const [volumeStorage, setVolumeStorage] = useState<{
    profile: string;
    storage: NonNullable<ModalBillingResponse["volume_storage"]>;
  } | null>(null);
  const [billingBusy, setBillingBusy] = useState(false);

  // Runtime Logs
  const [logs, setLogs] = useState<ModalLogLine[]>([]);
  const [logNotices, setLogNotices] = useState<ModalRuntimeLogNotice[]>([]);
  const [logsBusy, setLogsBusy] = useState(false);
  // Logs load once when the Modal CMD panel is first shown; after that only the log toolbar 새로고침 reloads them.
  const logsInitialLoadStarted = useRef(false);
  const [logFilter, setLogFilter] = useState<LogFilter>("all");
  const [logOpen, setLogOpen] = useState(true);
  const [logAutoScroll, setLogAutoScroll] = useState(true);
  const [logClearedBefore, setLogClearedBefore] = useState(0);
  const logRef = useRef<HTMLDivElement>(null);

  // Sync / Deploy tab state
  const [customNodes, setCustomNodes] = useState<ModalCustomNodeInventory | null>(null);
  const [customNodesError, setCustomNodesError] = useState("");
  const [redeployConfirm, setRedeployConfirm] = useState<"redeploy" | "custom_nodes" | null>(null);
  const [logoutConfirm, setLogoutConfirm] = useState(false);

  const [inventory, setInventory] = useState<ModalModelInventoryResponse | null>(null);
  const [inventoryFilter, setInventoryFilter] = useState<"all" | "problems" | "orphans" | "present">("problems");
  const [inventoryBusy, setInventoryBusy] = useState(false);
  const [inventoryError, setInventoryError] = useState("");
  const inventoryAutoLoadStarted = useRef(false);
  const [cleanupDialog, setCleanupDialog] = useState<{
    plan: ModalCleanupResponse | null;
    modelPaths: string[];
    loraPaths: string[];
    busy: boolean;
    error: string;
  } | null>(null);

  const [workflows, setWorkflows] = useState<ModalWorkflowItem[]>([]);
  const [workflowQuery, setWorkflowQuery] = useState("");
  const [workflowFilter, setWorkflowFilter] = useState<"all" | "synced" | "different" | "missing" | "invalid">("all");
  const [selectedWorkflows, setSelectedWorkflows] = useState<Set<string>>(() => new Set());
  const [workflowsCheckedAt, setWorkflowsCheckedAt] = useState("");
  const [workflowsBusy, setWorkflowsBusy] = useState(false);
  const [workflowsError, setWorkflowsError] = useState("");
  const [workflowCategory, setWorkflowCategory] = useState<WorkflowTab>("삽화");
  const [workflowGroupFilter, setWorkflowGroupFilter] = useState("");
  const [workflowCatalog, setWorkflowCatalog] = useState<{ catalog: WorkflowCatalog; groups: WorkflowGroup[] } | null>(null);
  const [workflowCatalogError, setWorkflowCatalogError] = useState("");
  const workflowsInitialLoadStarted = useRef(false);

  // LoRA sync tab state
  const [loraCatalog, setLoraCatalog] = useState<ModalLoraCatalogResponse | null>(null);
  const [loraRemoteLoaded, setLoraRemoteLoaded] = useState(false);
  const [loraCategory, setLoraCategory] = useState<LoraCategoryTab>("bot");
  const [loraFilter, setLoraFilter] = useState<LoraStateFilter>("all");
  const [loraQuery, setLoraQuery] = useState("");
  const [selectedLoras, setSelectedLoras] = useState<Set<string>>(() => new Set());
  const [loraBusy, setLoraBusy] = useState(false);
  const [loraError, setLoraError] = useState("");
  const [loraOperation, setLoraOperation] = useState<ModalLoraOperation | null>(null);
  const [loraDeleteConfirm, setLoraDeleteConfirm] = useState(false);
  const [loraDeleteError, setLoraDeleteError] = useState("");

  const draftChanges = draft && savedSettings ? diffPatch(draft, savedSettings) : {};
  const draftDirty = Object.keys(draftChanges).length > 0;
  const draftValidation = draft ? validateSettings(draft) : "";
  const toggleChangePending = Object.keys(pickToggleSettings(draftChanges)).length > 0;
  const [failedToggleSettings, setFailedToggleSettings] = useState<ModalToggleSetting[]>([]);

  const loadConfig = useCallback(async (signal?: AbortSignal) => {
    const data = await modalRequest<ModalConfigResponse>("config", undefined, signal);
    if (signal?.aborted) return;
    const nextDraft = toEditable(data.settings);
    setDraft(nextDraft);
    setSavedSettings(nextDraft);
  }, []);

  // runtime=1 requests in flight; runtime-dependent labels read "확인 중…" meanwhile.
  const [runtimeChecks, setRuntimeChecks] = useState(0);
  // Status responses can arrive out of order. Each request and each saved config takes the next sequence number,
  // and a response older than what is already shown is not applied, so a slow earlier status cannot restore
  // previous settings. A slow runtime check still fills in the runtime if no later runtime check was started.
  const statusSequence = useRef(0);
  const statusAppliedSequence = useRef(0);
  const runtimeStatusSequence = useRef(0);

  // Polls and other post-save refreshes use the cheap status. It carries no runtime snapshot, so the last runtime,
  // ComfyUI 웹 state, and deploy version stay until the next runtime check; they are dropped only when Modal is off
  // or the account is disconnected. includeRuntime is for page open, the status buttons, runtime-changing actions,
  // and saves of runtime-affecting settings; refreshAccount (status buttons only) re-checks the account instead of
  // using the server cache.
  const refreshStatus = useCallback(
    async (includeRuntime = false, signal?: AbortSignal, refreshAccount = false) => {
      const query = [includeRuntime ? "runtime=1" : "", refreshAccount ? "refresh=1" : ""].filter(Boolean).join("&");
      const sequence = ++statusSequence.current;
      if (includeRuntime) runtimeStatusSequence.current = sequence;
      if (includeRuntime) setRuntimeChecks((count) => count + 1);
      try {
        const data = await modalRequest<ModalStatusResponse>(`status${query ? `?${query}` : ""}`, undefined, signal);
        if (signal?.aborted) return;
        if (sequence < statusAppliedSequence.current) {
          if (includeRuntime && sequence === runtimeStatusSequence.current) {
            setStatus((prev) =>
              prev && prev.settings.enabled && prev.connected
                ? { ...prev, runtime: data.runtime, web: data.web, deployment_version: data.deployment_version }
                : prev,
            );
          }
          return;
        }
        statusAppliedSequence.current = sequence;
        setStatus((prev) =>
          includeRuntime || !prev || !data.settings.enabled || !data.connected
            ? data
            : { ...data, runtime: prev.runtime, web: prev.web, deployment_version: prev.deployment_version },
        );
        if (data.lora_operation) setLoraOperation(data.lora_operation);
        setDraft((prev) => {
          if (prev) return prev;
          const nextDraft = toEditable(data.settings);
          setSavedSettings(nextDraft);
          return nextDraft;
        });
        setError("");
      } finally {
        if (includeRuntime) setRuntimeChecks((count) => count - 1);
      }
    },
    [],
  );

  // Every settings change, including the toggles, goes through this one serialized autosave writer.
  const autosave = useWorkflowAutosave({
    label: "Modal 실행 설정",
    page: "modal-runtime",
    pageTitle: "Modal 실행 관리",
    onReview: () => setTab("runtime"),
    value: JSON.stringify(draft),
    dirty: draftDirty,
    // A pending switch change saves even if another field is invalid; only the switches are sent then.
    validation: toggleChangePending ? "" : draftValidation,
    delay: saveImmediately ? 0 : 600,
    paused: nameFieldEditing,
    save: async () => {
      if (!draft || !savedSettings) return;
      const changes = diffPatch(draft, savedSettings);
      const sent = validateSettings(draft) ? pickToggleSettings(changes) : changes;
      if (!Object.keys(sent).length) return;
      setSaveImmediately(false);
      setSavingPatch(sent);
      const sentToggles = modalToggleSettings.filter((key) => sent[key] !== undefined);
      try {
        const data = await modalRequest<ModalConfigResponse>("config", toConfigPatch(sent));
        const next = toEditable(data.settings);
        // Keep fields edited while the request was in flight; take the normalized value for the rest.
        const base = { ...savedSettings, ...sent };
        setSavedSettings(next);
        setDraft((current) => (current ? { ...next, ...diffPatch(current, base) } : next));
        statusAppliedSequence.current = ++statusSequence.current;
        setStatus((prev) => (prev ? { ...prev, settings: data.settings } : prev));
        if (sent.enabled !== undefined) {
          const msg = next.enabled ? "Modal 사용을 켰습니다." : "Modal 사용을 껐습니다.";
          setMessage(msg);
          notify(msg);
        }
        if (sent.lora_enabled !== undefined) {
          const msg = next.lora_enabled ? "Modal LoRA 학습 허용을 켰습니다." : "Modal LoRA 학습 허용을 껐습니다.";
          setMessage(msg);
          notify(msg);
        }
        setFailedToggleSettings([]);
        void refreshStatus(changesRuntimeStatus(sent)).catch(() => undefined);
      } catch (cause) {
        setFailedToggleSettings(sentToggles);
        throw cause;
      } finally {
        setSavingPatch(null);
      }
    },
  });

  // Shown under the switch whose save failed; the switch keeps the unsaved position until a retry succeeds.
  function toggleSaveError(key: ModalToggleSetting): string {
    return autosave.error && failedToggleSettings.includes(key) ? autosave.error : "";
  }

  // Runs before actions so they use the saved latest settings. Invalid edits stay unsaved; the action then uses
  // the saved settings and 입력 확인 필요 stays visible. A failed save stops the action, including a failed switch
  // save while another field is invalid.
  async function settleSettings(): Promise<boolean> {
    return (await autosave.settle()) || (!!draftValidation && !toggleChangePending);
  }

  const refreshLogs = useCallback(async (signal?: AbortSignal) => {
    setLogsBusy(true);
    try {
      const data = await modalRequest<ModalRuntimeLogsResponse>("runtime/logs?entries=400", undefined, signal);
      if (signal?.aborted) return;
      setLogs(data.logs || []);
      setLogNotices(modalRuntimeLogNotices(data.errors));
    } catch (cause) {
      if (!signal?.aborted) {
        setLogNotices([{ level: "error", message: cause instanceof Error ? cause.message : "로그를 불러오지 못했습니다." }]);
      }
    } finally {
      setLogsBusy(false);
    }
  }, []);

  const loadCustomNodes = useCallback(async (signal?: AbortSignal) => {
    setCustomNodesError("");
    try {
      const data = await modalRequest<ModalCustomNodesResponse>("custom-nodes", undefined, signal);
      if (!signal?.aborted) setCustomNodes(data.custom_nodes);
    } catch (cause) {
      if (!signal?.aborted) {
        setCustomNodesError(cause instanceof Error ? cause.message : "Custom Node 목록을 불러오지 못했습니다.");
      }
    }
  }, []);

  // Categories come from the 워크플로우 page catalog and its saved groups so both pages classify alike.
  const loadWorkflowCatalog = useCallback(async () => {
    setWorkflowCatalogError("");
    try {
      const [catalogResult, groupsResult] = await Promise.allSettled([
        workflowRequest<WorkflowCatalog>(),
        workflowRequest<WorkflowGroupsResponse>("/groups"),
      ]);
      if (catalogResult.status === "rejected") throw catalogResult.reason;
      const catalog = catalogResult.value.value;
      if (!Array.isArray(catalog.items)) throw new Error("워크플로우 목록을 확인할 수 없습니다.");
      if (groupsResult.status === "rejected") {
        setWorkflowCatalogError(
          groupsResult.reason instanceof Error ? groupsResult.reason.message : "그룹을 불러오지 못했습니다.",
        );
      }
      const saved = groupsResult.status === "fulfilled" ? savedWorkflowGroups(groupsResult.value.value) : null;
      setWorkflowCatalog({ catalog, groups: resolveWorkflowGroups(saved, catalog.defaultGroups) });
    } catch (cause) {
      setWorkflowCatalogError(cause instanceof Error ? cause.message : "워크플로우 분류를 불러오지 못했습니다.");
    }
  }, []);

  const loadWorkflows = useCallback(async (remote = false) => {
    setWorkflowsBusy(true);
    setWorkflowsError("");
    const catalogLoad = loadWorkflowCatalog();
    try {
      if (remote) {
        const data = await modalRequest<ModalRemoteWorkflowsResponse>("workflows/remote");
        await catalogLoad;
        setWorkflows(data.workflows || []);
        setWorkflowsCheckedAt(data.checked_at || "");
        setSelectedWorkflows((prev) => {
          const valid = new Set((data.workflows || []).map((item) => item.id));
          return new Set([...prev].filter((id) => valid.has(id)));
        });
      } else {
        const data = await modalRequest<{ ok: boolean; workflows: ModalWorkflowItem[]; errors?: { name: string; error: string }[] }>("workflows");
        await catalogLoad;
        setWorkflows(data.workflows || []);
        setWorkflowsCheckedAt("");
      }
    } catch (cause) {
      setWorkflowsError(cause instanceof Error ? cause.message : "워크플로우 목록을 불러오지 못했습니다.");
    } finally {
      await catalogLoad;
      setWorkflowsBusy(false);
    }
  }, [loadWorkflowCatalog]);

  // The reload after an operation passes announce=false so the operation result stays the visible notification.
  const loadLoras = useCallback(async (includeRemote = false, announce = true) => {
    setLoraBusy(true);
    setLoraError("");
    try {
      const data = await modalRequest<ModalLoraCatalogResponse>(
        `loras${includeRemote ? "?remote=1" : ""}`,
      );
      setLoraCatalog(data);
      setLoraRemoteLoaded(includeRemote);
      setSelectedLoras((prev) => {
        const valid = new Set((data.items || []).map((item) => item.key));
        return new Set([...prev].filter((key) => valid.has(key)));
      });
      if (includeRemote && announce) notify("원격 LoRA 동기화 상태를 조회했습니다.");
    } catch (cause) {
      setLoraError(cause instanceof Error ? cause.message : "LoRA 목록을 불러오지 못했습니다.");
    } finally {
      setLoraBusy(false);
    }
  }, [notify]);

  // The form needs only the saved settings, so it opens as soon as config returns. Status loads in the background:
  // the cheap status fills the account state first, and one runtime check shows whether ComfyUI 웹 is running.
  useEffect(() => {
    const controller = new AbortController();
    const reportLoadError = (cause: unknown, fallback: string) => {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : fallback);
    };
    setLoading(true);
    void loadConfig(controller.signal)
      .catch((cause) => reportLoadError(cause, "Modal 설정을 불러오지 못했습니다."))
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
    void refreshStatus(false, controller.signal).catch((cause) =>
      reportLoadError(cause, "Modal 상태를 불러오지 못했습니다."),
    );
    void refreshStatus(true, controller.signal).catch(() => undefined);
    return () => controller.abort();
  }, [loadConfig, refreshStatus]);

  // Poll status while visible and Modal is enabled or an operation is running.
  const heavyOperationRunning =
    status?.install?.state === "running" ||
    status?.deployment?.state === "running" ||
    status?.probe?.state === "running" ||
    loraOperation?.state === "running";
  const anyOperationRunning = status?.auth?.state === "running" || heavyOperationRunning;
  const prevAuthState = useRef<string>("");

  useEffect(() => {
    const nextAuthState = status?.auth?.state || "";
    if (prevAuthState.current === "running" && nextAuthState === "completed") {
      notify("Modal 계정 연결이 완료되었습니다.");
      // The runtime was not checked while disconnected.
      void refreshStatus(true).catch(() => undefined);
    }
    prevAuthState.current = nextAuthState;
  }, [status?.auth?.state, notify, refreshStatus]);

  // A finished deploy or sync can change the deployed App and its version, which only the runtime check reports.
  const prevDeployStates = useRef("");
  useEffect(() => {
    const next = `${status?.deployment?.state || ""}|${status?.install?.state || ""}`;
    const [prevDeployment, prevInstall] = prevDeployStates.current.split("|");
    if (
      (prevDeployment === "running" && status?.deployment?.state !== "running") ||
      (prevInstall === "running" && status?.install?.state !== "running")
    ) {
      void refreshStatus(true).catch(() => undefined);
    }
    prevDeployStates.current = next;
  }, [status?.deployment?.state, status?.install?.state, refreshStatus]);

  // While ComfyUI 웹 starts or stops, its state is reported only by the runtime check, so polls include it until
  // the transition ends.
  const webTransitioning = status?.web?.state === "starting" || status?.web?.state === "stopping";

  // When a LoRA operation finishes (completed or failed), announce the result once and reload the list: remote
  // contents may have changed, so the selection keeps only items that still exist and a deleted item cannot be
  // submitted again. Only the running → finished change fires, so polls and page revisits stay quiet.
  const prevLoraOperationState = useRef("");
  useEffect(() => {
    const nextState = loraOperation?.state || "";
    if (prevLoraOperationState.current === "running" && nextState && nextState !== "running") {
      notify(
        loraOperation?.message ||
          (nextState === "completed" ? "LoRA 작업이 완료되었습니다." : "LoRA 작업이 실패했습니다."),
      );
      void loadLoras(loraRemoteLoaded, false);
    }
    prevLoraOperationState.current = nextState;
  }, [loraOperation?.state, loraOperation?.message, loraRemoteLoaded, loadLoras, notify]);

  useEffect(() => {
    if (!pageVisible || loading) return;
    if (!status?.settings?.enabled && !anyOperationRunning) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const seconds = Math.max(2, Math.min(60, Number(status?.settings?.status_refresh_seconds || 5)));
    const tick = async () => {
      try {
        await refreshStatus(webTransitioning && Boolean(status?.settings?.enabled), controller.signal);
        if (tab === "loras" && loraOperation?.state === "running") {
          const op = await modalRequest<{ ok: boolean; operation: ModalLoraOperation }>("loras/operation", undefined, controller.signal);
          if (!controller.signal.aborted) setLoraOperation(op.operation);
        }
      } catch {
        // Keep polling gracefully; transient failures are already surfaced by manual actions.
      } finally {
        if (!controller.signal.aborted) timer = setTimeout(tick, (anyOperationRunning ? 2 : seconds) * 1000);
      }
    };
    timer = setTimeout(tick, (anyOperationRunning ? 2 : seconds) * 1000);
    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [pageVisible, loading, status?.settings?.enabled, status?.settings?.status_refresh_seconds, anyOperationRunning, webTransitioning, tab, loraOperation?.state, refreshStatus]);

  // Load logs/tab-specific data on tab open. Modal CMD logs load once, the first time the panel is shown.
  useEffect(() => {
    if (!pageVisible) return;
    if (tab === "runtime" && status?.settings?.enabled && logOpen && !logsInitialLoadStarted.current) {
      logsInitialLoadStarted.current = true;
      void refreshLogs();
    }
    if (tab === "sync") {
      if (!customNodes) void loadCustomNodes();
      if (workflows.length === 0 && !workflowsInitialLoadStarted.current) {
        workflowsInitialLoadStarted.current = true;
        void loadWorkflows(false);
      }
    }
    if (tab === "loras" && !loraCatalog) {
      void loadLoras(false);
    }
  }, [pageVisible, tab, status?.settings?.enabled, logOpen, customNodes, workflows.length, loraCatalog, refreshLogs, loadCustomNodes, loadWorkflows, loadLoras]);

  // Load the remote model inventory once when "동기화 · 배포" opens with Modal on and connected, so the cleanup
  // button shows its count without a manual query. A failed load is not retried automatically; the error and the
  // "원격 모델 조회" button stay available.
  const inventoryCanQuery = Boolean(status?.settings?.enabled && status?.connected);
  useEffect(() => {
    if (!pageVisible || tab !== "sync" || !inventoryCanQuery) return;
    if (inventory || inventoryBusy || inventoryAutoLoadStarted.current) return;
    void queryModelInventory(false);
    // queryModelInventory is recreated each render; the ref guard keeps this to a single load.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pageVisible, tab, inventoryCanQuery, inventory, inventoryBusy]);

  useLayoutEffect(() => {
    if (logAutoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs.length, logFilter, logOpen, logAutoScroll]);

  // Toggles pass immediate so they skip the debounce; all changes share the autosave writer.
  function updateDraft(patch: Partial<EditableModalSettings>, immediate = false) {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setSaveImmediately(immediate);
    setMessage("");
    setError("");
  }

  // Name fields save when editing ends (blur or Enter) so half-typed names are never saved; Escape restores the value at focus.
  function nameFieldProps(key: ModalNameField) {
    const commit = (value: string) => {
      const patch: Partial<EditableModalSettings> = {};
      patch[key] = value;
      updateDraft(patch);
    };
    return {
      value: draft?.[key] ?? "",
      spellCheck: false,
      autoComplete: "off",
      onChange: (event: React.ChangeEvent<HTMLInputElement>) => commit(event.target.value),
      onFocus: () => {
        nameFieldOriginal.current = draft?.[key] ?? "";
        setNameFieldEditing(true);
      },
      // Save as soon as editing ends so leaving the page right after typing does not drop the change.
      onBlur: () => {
        setNameFieldEditing(false);
        setSaveImmediately(true);
      },
      onKeyDown: (event: React.KeyboardEvent<HTMLInputElement>) => {
        if (event.key === "Enter") {
          event.preventDefault();
          event.currentTarget.blur();
        } else if (event.key === "Escape") {
          event.preventDefault();
          commit(nameFieldOriginal.current);
        }
      },
    };
  }

  function toggleModalEnabled(checked: boolean) {
    if (enabledToggleSaving) return;
    // After a failed save the draft already holds this value, so retry the pending save instead.
    if (draft?.enabled === checked && savedSettings?.enabled !== checked) {
      void autosave.retry();
      return;
    }
    updateDraft({ enabled: checked }, true);
  }

  function toggleLoraEnabled(checked: boolean) {
    if (loraToggleSaving) return;
    updateDraft({ lora_enabled: checked }, true);
  }

  async function runAction(
    actionName: string,
    requestPath: string,
    body: unknown,
    successMessage: string,
  ) {
    if (pending) return;
    setPending(actionName);
    setError("");
    setMessage("");
    try {
      if (!(await settleSettings())) return;
      await modalRequest(requestPath, body);
      setMessage(successMessage);
      notify(successMessage);
      await refreshStatus(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "요청을 처리하지 못했습니다.");
    } finally {
      setPending("");
    }
  }

  async function confirmLogout() {
    if (pending) return;
    setPending("disconnect");
    setError("");
    setMessage("");
    try {
      const profile = draft?.profile.trim() || status?.settings.profile || "soya-comfy";
      const result = await modalRequest<{ ok: boolean; profile: string; removed: boolean; env_override?: boolean }>(
        "disconnect",
        { profile },
      );
      setLogoutConfirm(false);
      setVolumeStorage(null);
      setInventory(null);
      inventoryAutoLoadStarted.current = false;
      workflowsInitialLoadStarted.current = false;
      setWorkflows([]);
      setWorkflowsCheckedAt("");
      setSelectedWorkflows(new Set());
      setLoraCatalog(null);
      setLoraRemoteLoaded(false);
      setSelectedLoras(new Set());
      setLogs([]);
      setLogNotices([]);
      logsInitialLoadStarted.current = false;
      const msg = result.env_override
        ? `프로필(${result.profile}) 토큰을 제거했지만, 환경 변수(MODAL_TOKEN_ID/SECRET)가 설정되어 있어 연결 상태가 유지될 수 있습니다.`
        : `Modal 계정(${result.profile})에서 로그아웃했습니다.`;
      setMessage(msg);
      notify(msg);
      await refreshStatus(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Modal 계정 로그아웃에 실패했습니다.");
    } finally {
      setPending("");
    }
  }

  async function fetchBilling() {
    if (billingBusy) return;
    setBillingBusy(true);
    setError("");
    try {
      const profile = status?.settings.profile ?? "";
      const data = await modalRequest<ModalBillingResponse>("billing?refresh=1&volumes=1");
      setVolumeStorage(data.volume_storage ? { profile, storage: data.volume_storage } : null);
      // The forced call refilled the server billing cache; status picks it up without another remote query.
      await refreshStatus();
      notify("이번 달 비용과 볼륨 저장 용량을 조회했습니다.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "비용 정보를 조회하지 못했습니다.");
    } finally {
      setBillingBusy(false);
    }
  }

  // The automatic load on opening the tab stays quiet; only the "원격 모델 조회" button announces the result.
  async function queryModelInventory(announce = true) {
    if (inventoryBusy) return;
    inventoryAutoLoadStarted.current = true;
    setInventoryBusy(true);
    setInventoryError("");
    try {
      const data = await modalRequest<ModalModelInventoryResponse>("models");
      setInventory(data);
      if (announce) notify("원격 모델 인벤토리를 조회했습니다.");
    } catch (cause) {
      setInventoryError(cause instanceof Error ? cause.message : "원격 모델 인벤토리를 조회하지 못했습니다.");
    } finally {
      setInventoryBusy(false);
    }
  }

  async function previewOrphanCleanup() {
    if (!inventory?.orphans.length) return;
    const modelPaths = inventory.orphans.filter((item) => item.kind === "model").map((item) => item.path);
    const loraPaths = inventory.orphans.filter((item) => item.kind === "lora").map((item) => item.path);
    setCleanupDialog({ plan: null, modelPaths, loraPaths, busy: true, error: "" });
    try {
      const plan = await modalRequest<ModalCleanupResponse>("models/cleanup", {
        model_paths: modelPaths,
        lora_paths: loraPaths,
        dry_run: true,
      });
      setCleanupDialog({ plan, modelPaths, loraPaths, busy: false, error: "" });
    } catch (cause) {
      setCleanupDialog({
        plan: null,
        modelPaths,
        loraPaths,
        busy: false,
        error: cause instanceof Error ? cause.message : "정리 대상을 확인하지 못했습니다.",
      });
    }
  }

  async function confirmOrphanCleanup() {
    if (!cleanupDialog?.plan) return;
    setCleanupDialog((prev) => (prev ? { ...prev, busy: true, error: "" } : prev));
    try {
      const result = await modalRequest<ModalCleanupResponse>("models/cleanup", {
        model_paths: cleanupDialog.plan.approved_models,
        lora_paths: cleanupDialog.plan.approved_loras,
        dry_run: false,
      });
      notify(`미관리 원격 파일 ${result.deleted}개를 삭제했습니다.`);
      setCleanupDialog(null);
      await queryModelInventory();
    } catch (cause) {
      setCleanupDialog((prev) =>
        prev
          ? {
              ...prev,
              busy: false,
              error: cause instanceof Error ? cause.message : "원격 파일을 삭제하지 못했습니다.",
            }
          : prev,
      );
    }
  }

  async function startWorkflowSync() {
    const ids = [...selectedWorkflows];
    if (!ids.length) return;
    await runAction(
      "sync-workflows",
      "install",
      { workflow_ids: ids },
      `선택한 워크플로우 ${ids.length}개의 동기화를 시작했습니다.`,
    );
  }

  async function startLoraAction(action: "upload" | "sync" | "delete") {
    const itemKeys = [...selectedLoras];
    if (!itemKeys.length || loraBusy) return;
    setLoraBusy(true);
    setLoraError("");
    setLoraDeleteError("");
    // Delete failures stay inside the open confirm dialog so the user sees them and can retry.
    const reportError = (message: string) => (action === "delete" ? setLoraDeleteError(message) : setLoraError(message));
    try {
      if (!(await settleSettings())) {
        reportError("Modal 설정을 자동 저장하지 못해 작업을 시작하지 않았습니다. 자동 저장 다시 시도 후 다시 실행하세요.");
        return;
      }
      const data = await modalRequest<{ ok: boolean; operation: ModalLoraOperation }>(
        "loras/operation",
        { action, item_keys: itemKeys },
      );
      setLoraOperation(data.operation);
      closeLoraDeleteConfirm();
      notify(
        action === "delete"
          ? "선택한 원격 LoRA 삭제를 시작했습니다."
          : action === "sync"
            ? "선택한 LoRA 동기화를 시작했습니다."
            : "선택한 LoRA 업로드를 시작했습니다.",
      );
    } catch (cause) {
      reportError(cause instanceof Error ? cause.message : "LoRA 작업을 시작하지 못했습니다.");
    } finally {
      setLoraBusy(false);
    }
  }

  function closeLoraDeleteConfirm() {
    setLoraDeleteConfirm(false);
    setLoraDeleteError("");
  }

  const gpuProfiles = status?.settings?.gpu_profiles?.length
    ? status.settings.gpu_profiles
    : fallbackGpuProfiles;
  const workerGpuMeta = gpuProfiles.find((item) => item.id === draft?.worker_gpu);
  const webGpuMeta = gpuProfiles.find((item) => item.id === draft?.web_gpu);
  const billing = status?.billing;
  const visibleVolumeStorage =
    volumeStorage &&
    status?.settings.enabled &&
    status.connected &&
    volumeStorage.profile === status.settings.profile
      ? volumeStorage.storage
      : null;
  const billingSummary = billing?.summary;
  const billingNote = formatModalBillingNote(billing);
  const billingFreeAllowanceNote = formatModalBillingFreeAllowanceNote(billingSummary);
  const accountInfo = status?.account;
  const deployVersion = status?.deployment_version;
  const deployVersionLabel = (() => {
    if (!deployVersion) return "—";
    if (deployVersion.state === "up_to_date") return "최신 버전";
    if (deployVersion.state === "outdated") return "업데이트 필요";
    if (deployVersion.state === "not_deployed") return "미배포";
    return "—";
  })();
  const deployVersionTone: "green" | "rose" | "neutral" =
    deployVersion?.state === "up_to_date"
      ? "green"
      : deployVersion?.state === "outdated" || deployVersion?.state === "not_deployed"
        ? "rose"
        : "neutral";
  const primaryDeployLabel =
    deployVersion?.state === "not_deployed"
      ? "최초 앱 배포"
      : deployVersion?.state === "outdated"
        ? "최신 버전으로 배포"
        : "기본 앱 재배포";

  const runtimeStateLabel = (() => {
    if (!status) return "확인 중…";
    if (!status.settings.enabled) return "비활성";
    if (!status.connected) return "계정 연결 필요";
    if (status.deployment?.state === "running") return "배포 중";
    if (status.runtime?.available) {
      return (status.runtime.num_total_runners ?? 0) > 0 ? "실행 중" : "유휴 (0개)";
    }
    if (status.runtime?.reason === "app_not_deployed") return "미배포";
    if (!status.runtime) return runtimeChecks > 0 ? "확인 중…" : "확인 전";
    return "상태 확인 필요";
  })();

  // ComfyUI 웹 is reported only by the runtime check; until then it is unknown, never "꺼짐".
  const webStateLabel = (() => {
    const state = status?.web?.state;
    if (state === "running") return "실행 중";
    if (state === "starting") return "시작 중";
    if (state === "stopping") return "종료 중";
    if (state === "stopped") return "꺼짐";
    if (state === "failed" || state === "unknown") return "상태 확인 필요";
    return !status || runtimeChecks > 0 ? "확인 중…" : "확인 전";
  })();

  const runtimeTone: "green" | "rose" | "lavender" | "neutral" =
    runtimeStateLabel === "실행 중"
      ? "green"
      : runtimeStateLabel === "계정 연결 필요" || runtimeStateLabel === "미배포"
        ? "rose"
        : runtimeStateLabel === "배포 중"
          ? "lavender"
          : "neutral";

  const filteredLogs = useMemo(
    () =>
      logs.filter(
        (entry) =>
          (entry.time ?? 0) >= logClearedBefore && logMatchesFilter(entry, logFilter),
      ),
    [logs, logFilter, logClearedBefore],
  );

  // Modal workflow IDs are SOYA_USER filenames, which the catalog lists in localPaths.
  const workflowCatalogItemByPath = useMemo(() => {
    const byPath = new Map<string, WorkflowItem>();
    for (const item of workflowCatalog?.catalog.items || []) {
      for (const path of item.localPaths) byPath.set(path, item);
    }
    return byPath;
  }, [workflowCatalog]);

  const workflowTabsById = useMemo(
    () =>
      new Map(
        workflows.map((item) => {
          const catalogItem = workflowCatalogItemByPath.get(item.id);
          return [
            item.id,
            catalogItem && workflowCatalog
              ? workflowTabsForItem(catalogItem, workflowCatalog.groups, workflowCatalog.catalog.defaultGroups)
              : new Set<WorkflowTab>(["미분류"]),
          ];
        }),
      ),
    [workflows, workflowCatalogItemByPath, workflowCatalog],
  );

  const workflowCategoryTabs: Record<string, string> = useMemo(
    () =>
      Object.fromEntries(
        workflowTabs.map((tab) => [
          tab,
          `${tab} (${workflows.filter((item) => workflowTabsById.get(item.id)?.has(tab)).length})`,
        ]),
      ),
    [workflows, workflowTabsById],
  );

  const workflowCategoryGroupLabel = workflowGroupLabel(workflowCategory);
  const workflowCategoryGroups = useMemo(
    () => workflowGroupsInTab(workflowCatalog?.groups || [], workflowCategory),
    [workflowCatalog, workflowCategory],
  );
  const activeWorkflowGroup = workflowCategoryGroups.find((group) => group.id === workflowGroupFilter);

  const visibleWorkflows = useMemo(() => {
    const q = workflowQuery.trim().toLowerCase();
    return workflows.filter((item) => {
      if (!workflowTabsById.get(item.id)?.has(workflowCategory)) return false;
      if (
        activeWorkflowGroup &&
        !activeWorkflowGroup.itemIds.includes(workflowCatalogItemByPath.get(item.id)?.id ?? "")
      ) {
        return false;
      }
      if (workflowFilter !== "all" && item.sync_state !== workflowFilter) return false;
      if (q && !`${item.source_name} ${item.id}`.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [
    workflows,
    workflowTabsById,
    workflowCategory,
    activeWorkflowGroup,
    workflowCatalogItemByPath,
    workflowQuery,
    workflowFilter,
  ]);

  const inventoryRows = useMemo(() => {
    if (!inventory) return [];
    if (inventoryFilter === "all") return [...inventory.items, ...inventory.orphans];
    if (inventoryFilter === "orphans") return inventory.orphans;
    if (inventoryFilter === "present") {
      return inventory.items.filter((item) => item.state === "present" && item.size_match);
    }
    return [
      ...inventory.items.filter((item) => item.state === "missing" || !item.size_match),
      ...inventory.orphans,
    ];
  }, [inventory, inventoryFilter]);

  // Why "미관리(Orphan) 모델 정리" cannot run right now; empty when it can. A query error is shown as the error itself.
  const orphanCleanupBlockedReason = inventoryBusy
    ? "원격 모델을 조회하는 중입니다…"
    : !status?.settings?.enabled
      ? "Modal 사용이 꺼져 있어 원격 모델을 조회할 수 없습니다."
      : !status?.connected
        ? "Modal 계정이 연결되지 않아 원격 모델을 조회할 수 없습니다."
        : inventoryError
          ? inventoryError
          : !inventory
            ? "원격 모델을 조회하면 정리할 수 있습니다."
            : !inventory.orphans.length
              ? "미관리 모델이 없습니다."
              : "";

  const hasInstanceLoras = Boolean(
    loraCatalog?.items.some((item) => item.category === "instance"),
  );
  const loraCategoryTabs: Record<string, string> = useMemo(() => {
    const items = loraCatalog?.items || [];
    const count = (cat: string) => items.filter((item) => item.category === cat).length;
    return {
      bot: `봇 (${count("bot")})`,
      asset: `에셋 (${count("asset")})`,
      style: `그림체 (${count("style")})`,
      ...(hasInstanceLoras ? { instance: `인스턴스 (${count("instance")})` } : {}),
    };
  }, [loraCatalog, hasInstanceLoras]);

  const visibleLoras: ModalLoraCatalogItem[] = useMemo(() => {
    const items = loraCatalog?.items || [];
    const q = loraQuery.trim().toLowerCase();
    return items.filter((item) => {
      if (item.category !== loraCategory) return false;
      if (loraFilter !== "all" && item.sync_state !== loraFilter) return false;
      if (
        q &&
        !`${item.display_name} ${item.display_subtitle} ${item.name} ${item.detail}`
          .toLowerCase()
          .includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [loraCatalog, loraCategory, loraFilter, loraQuery]);

  const deployment: ModalDeploymentState | undefined = status?.deployment;
  const installState: ModalInstallState | undefined = status?.install;
  const webState = status?.web;
  const modalBlockedBanner =
    status && (!status.connected || !status.settings.enabled) ? (
      <div className="modal-version-alert" role="alert">
        <div className="stack">
          <strong>
            {!status.connected
              ? "Modal 계정이 연결되지 않아 배포·동기화를 실행할 수 없습니다."
              : "Modal 사용이 꺼져 있어 배포·동기화 버튼이 비활성화되어 있습니다."}
          </strong>
          <p className="field-help">
            {!status.connected
              ? "실행 관리 탭에서 브라우저로 계정 연결을 먼저 완료하세요."
              : "아래 버튼을 눌러 Modal 사용을 켜면 즉시 배포·동기화를 진행할 수 있습니다."}
          </p>
          {status.connected && toggleSaveError("enabled") && (
            <p className="field-error">Modal 사용 설정을 저장하지 못했습니다: {toggleSaveError("enabled")}</p>
          )}
        </div>
        {!status.connected ? (
          <button
            type="button"
            className="button secondary"
            onClick={() => setTab("runtime")}
          >
            실행 관리로 이동
          </button>
        ) : (
          <button
            type="button"
            className="button primary"
            disabled={enabledToggleSaving}
            onClick={() => void toggleModalEnabled(true)}
          >
            {enabledToggleSaving ? "켜는 중…" : "Modal 사용 켜기"}
          </button>
        )}
      </div>
    ) : null;

  return (
    <div className="stack modal-runtime-page">
      <SettingsTabs
        id="modal-runtime"
        label="클라우드 Modal 관리 영역"
        values={{
          runtime: "실행 관리",
          sync: "동기화 · 배포",
          loras: "LoRA 동기화",
        }}
        value={tab}
        onChange={(next) => setTab(next as TabId)}
      />

      {error && (
        <p className="field-error" role="alert">
          {error}
        </p>
      )}
      {autosave.error && (
        <div className="comfy-runtime-actions">
          <p className="field-error" role="alert">
            Modal 설정을 자동 저장하지 못했습니다: {autosave.error}
          </p>
          <button
            type="button"
            className="button secondary"
            disabled={autosave.busy || !!autosave.inputError}
            onClick={() => void autosave.retry()}
          >
            <RefreshCw size={15} />
            자동 저장 다시 시도
          </button>
        </div>
      )}
      {message && (
        <p className="field-help" role="status">
          {message}
        </p>
      )}

      {tab === "runtime" && (
        <div
          id="modal-runtime-panel-runtime"
          role="tabpanel"
          aria-labelledby="modal-runtime-tab-runtime"
          className="stack"
        >
          {loading || !draft ? (
            <p role="status">Modal 설정을 불러오는 중…</p>
          ) : (
            <>
              <Panel
                title="계정 및 연결 설정"
                aside={
                  <Badge tone={status?.connected ? "green" : "neutral"}>
                    {!status ? "확인 중…" : status.connected ? "계정 연결됨" : "미연결"}
                  </Badge>
                }
              >
                <div className="panel-body form-stack">
                  <div className="setting-row">
                    <div>
                      <strong>Modal 사용</strong>
                      <p>생성·학습 요청이 올 때 GPU 워커를 자동으로 켜고, 유휴 시간이 지나면 0개로 줄입니다.</p>
                    </div>
                    <Toggle
                      label="Modal 사용"
                      checked={draft.enabled}
                      disabled={enabledToggleSaving}
                      onChange={(enabled) => void toggleModalEnabled(enabled)}
                    />
                  </div>
                  {toggleSaveError("enabled") && (
                    <p className="field-error" role="alert">
                      Modal 사용 설정을 저장하지 못했습니다: {toggleSaveError("enabled")}
                    </p>
                  )}
                  <div className="modal-inline-row">
                    <label className="field">
                      Modal 계정 프로필
                      <input {...nameFieldProps("profile")} />
                    </label>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!!pending || status?.auth?.state === "running"}
                      onClick={() =>
                        void runAction(
                          "connect",
                          "connect",
                          { profile: draft.profile.trim() || "soya-comfy" },
                          "브라우저에서 Modal 로그인과 Workspace 선택을 완료하세요.",
                        )
                      }
                    >
                      <Link2 size={15} />
                      {status?.auth?.state === "running" ? "연결 대기 중…" : "브라우저로 계정 연결"}
                    </button>
                    {status?.auth?.state === "running" && (
                      <button
                        type="button"
                        className="button danger"
                        disabled={!!pending}
                        onClick={() =>
                          void runAction(
                            "connect-cancel",
                            "connect/cancel",
                            {},
                            "Modal 계정 연결을 취소했습니다.",
                          )
                        }
                      >
                        <Square size={14} />
                        {pending === "connect-cancel" ? "취소 중…" : "연결 취소"}
                      </button>
                    )}
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!status?.connected || !!pending || heavyOperationRunning}
                      onClick={() => setLogoutConfirm(true)}
                    >
                      <LogOut size={15} />
                      {pending === "disconnect" ? "로그아웃 중…" : "로그아웃"}
                    </button>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!!pending}
                      onClick={() => void refreshStatus(true, undefined, true)}
                    >
                      <RefreshCw size={15} />
                      상태 확인
                    </button>
                  </div>
                  {status?.connected && (
                    <p className="field-help" role="status">
                      연결 정보: 프로필 {accountInfo?.profile || status.settings.profile}
                      {accountInfo?.workspace ? ` · Workspace: ${accountInfo.workspace}` : ""}
                      {accountInfo?.user ? ` · 사용자: ${accountInfo.user}` : ""}
                    </p>
                  )}
                  {status?.auth?.state === "running" ? (
                    <div className="modal-version-box" role="status">
                      <p className="field-help">{status.auth.message || "브라우저에서 Modal 로그인과 Workspace 선택을 완료하세요."}</p>
                      {status.auth.url ? (
                        <>
                          <div className="comfy-runtime-actions">
                            <button
                              type="button"
                              className="button primary"
                              onClick={() =>
                                status.auth?.url &&
                                window.open(status.auth.url, "_blank", "noopener,noreferrer")
                              }
                            >
                              <ExternalLink size={14} />
                              Modal 인증 페이지 열기
                            </button>
                            <button
                              type="button"
                              className="button secondary"
                              onClick={() => {
                                if (!status.auth?.url) return;
                                void navigator.clipboard?.writeText(status.auth.url);
                                notify("인증 URL을 복사했습니다.");
                              }}
                            >
                              <Copy size={14} />
                              인증 URL 복사
                            </button>
                          </div>
                          <p className="resource-file-path">{status.auth.url}</p>
                        </>
                      ) : (
                        <p className="field-help">인증 링크를 준비하는 중…</p>
                      )}
                      {status.auth.code && (
                        <div className="comfy-runtime-actions">
                          <span>
                            인증 코드: <strong>{status.auth.code}</strong>
                          </span>
                          <button
                            type="button"
                            className="button secondary"
                            onClick={() => {
                              if (!status.auth?.code) return;
                              void navigator.clipboard?.writeText(status.auth.code);
                              notify("인증 코드를 복사했습니다.");
                            }}
                          >
                            <Copy size={14} />
                            코드 복사
                          </button>
                        </div>
                      )}
                    </div>
                  ) : (
                    status?.auth?.state &&
                    status.auth.state !== "idle" && (
                      <p
                        className={status.auth.state === "failed" ? "field-error" : "field-help"}
                        role="status"
                      >
                        {status.auth.message}
                      </p>
                    )
                  )}
                  <div className="modal-form-grid">
                    <label className="field">
                      환경 (Environment)
                      <input {...nameFieldProps("environment")} />
                    </label>
                    <label className="field">
                      App 이름
                      <input {...nameFieldProps("deployment_name")} />
                    </label>
                    <label className="field">
                      모델 다운로드 경로
                      <select
                        value={draft.model_source}
                        onChange={(event) =>
                          updateDraft({ model_source: event.target.value as ModalModelSource })
                        }
                      >
                        <option value="local_first">로컬 다운로드 후 업로드 (Local First)</option>
                        <option value="cloud_direct">원격 저장소에서 Modal로 직접 다운로드 (Cloud Direct)</option>
                      </select>
                    </label>
                    <label className="field">
                      월간 무료 크레딧 기준 (USD)
                      <input
                        type="number"
                        min={1}
                        max={100000}
                        step={1}
                        value={draft.monthly_credit_usd}
                        onChange={(event) => updateDraft({ monthly_credit_usd: event.target.value })}
                      />
                    </label>
                  </div>
                </div>
              </Panel>

              <Panel
                title="Modal 사용 기능"
                aside={
                  <Badge tone={draft.lora_enabled ? "green" : "neutral"}>
                    {loraToggleSaving ? "저장 중…" : draft.lora_enabled ? "활성" : "비활성"}
                  </Badge>
                }
              >
                <div className="panel-body form-stack">
                  <div className="setting-row">
                    <div>
                      <strong>LoRA 학습</strong>
                      <p>
                        에셋 LoRA · 봇 LoRA · 그림체 LoRA 학습에서 로컬 GPU, Modal 클라우드,
                        또는 로컬 + Modal 동시 실행을 선택할 수 있습니다.
                      </p>
                    </div>
                    <Toggle
                      label="Modal LoRA 학습 허용"
                      checked={draft.lora_enabled}
                      disabled={loraToggleSaving}
                      onChange={(checked) => void toggleLoraEnabled(checked)}
                    />
                  </div>
                  {toggleSaveError("lora_enabled") && (
                    <p className="field-error" role="alert">
                      Modal LoRA 학습 허용 설정을 저장하지 못했습니다: {toggleSaveError("lora_enabled")}
                    </p>
                  )}
                  {draft.lora_enabled && (!draft.enabled || !status?.connected) && (
                    <p className="field-help">
                      실제 실행하려면 위에서 Modal 사용을 켜고 계정을 연결하세요.
                    </p>
                  )}
                </div>
              </Panel>

              <Panel
                title="실행 상태 및 비용"
                aside={<Badge tone={runtimeTone}>{runtimeStateLabel}</Badge>}
              >
                <div className="panel-body form-stack">
                  <div className="modal-metrics-grid">
                    <div className="modal-metric-card">
                      <small>계정</small>
                      <strong>
                        {!status ? "확인 중…" : status.connected ? `연결됨 (${status.settings.profile})` : "미연결"}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>작업 워커 GPU ({draft.worker_gpu})</small>
                      <strong>
                        {status?.runtime?.available ? `${status.runtime.num_total_runners ?? 0}개` : "—"}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>실행 입력 / 대기</small>
                      <strong>
                        {status?.runtime?.available
                          ? `${status.runtime.num_running_inputs ?? 0} / ${status.runtime.backlog ?? 0}`
                          : "—"}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>ComfyUI 웹</small>
                      <strong>{webStateLabel}</strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>배포 버전</small>
                      <strong>
                        {deployVersionLabel}
                        {deployVersion?.expected?.comfy_version
                          ? ` (ComfyUI ${deployVersion.expected.comfy_version})`
                          : ""}
                      </strong>
                    </div>
                  </div>
                  {status?.connected &&
                    status?.settings.enabled &&
                    (deployVersion?.state === "not_deployed" || deployVersion?.state === "outdated") && (
                      <div className="modal-version-alert" role="alert">
                        <div className="stack">
                          <strong>
                            {deployVersion.state === "not_deployed"
                              ? "현재 Modal 계정에 앱이 아직 배포되지 않았습니다."
                              : "현재 Modal 계정에 최신 버전이 배포되지 않았습니다."}
                          </strong>
                          {deployVersion.reasons.length > 0 && (
                            <p className="field-help">{deployVersion.reasons.join(" · ")}</p>
                          )}
                        </div>
                        <button
                          type="button"
                          className="button primary"
                          disabled={!!pending || deployment?.state === "running"}
                          onClick={() => setRedeployConfirm("redeploy")}
                        >
                          {deployVersion.state === "not_deployed"
                            ? "최초 앱 배포"
                            : "최신 버전으로 업데이트"}
                        </button>
                      </div>
                    )}
                  <div className="modal-metrics-grid">
                    <div className="modal-metric-card">
                      <small>이번 달 사용액</small>
                      <strong>
                        {billing?.available
                          ? formatUsd(billingSummary?.usage_cost ?? billingSummary?.metered_cost)
                          : "—"}
                      </strong>
                      {billing?.available && billingFreeAllowanceNote && <small>{billingFreeAllowanceNote}</small>}
                    </div>
                    <div className="modal-metric-card">
                      <small>크레딧·할인 조정액</small>
                      <strong>
                        {billing?.available
                          ? formatUsd(billingSummary?.credit_adjustment_total ?? billingSummary?.adjustment_total)
                          : "—"}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>실제 청구 대상</small>
                      <strong>{billing?.available ? formatUsd(billingSummary?.billed_cost) : "—"}</strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>월 크레딧 잔여 추정</small>
                      <strong>
                        {billing?.available ? formatUsd(billingSummary?.remaining_credit_estimate) : "—"}
                      </strong>
                    </div>
                  </div>
                  <div className="comfy-runtime-actions">
                    <button
                      type="button"
                      className="button secondary"
                      disabled={billingBusy || !status?.settings.enabled || !status?.connected}
                      onClick={() => void fetchBilling()}
                    >
                      <RefreshCw size={15} />
                      {billingBusy ? "조회 중…" : "이번 달 비용 조회"}
                    </button>
                    {visibleVolumeStorage && (
                      <span className="field-help">
                        Volume 사용량: {bytes(visibleVolumeStorage.total_bytes || 0)} (모델{" "}
                        {bytes(visibleVolumeStorage.model_bytes || 0)} · LoRA{" "}
                        {bytes(visibleVolumeStorage.lora_bytes || 0)})
                      </span>
                    )}
                    {billingNote && (
                      <span className={billing?.error ? "field-error" : "field-help"}>{billingNote}</span>
                    )}
                  </div>
                </div>
              </Panel>

              <Panel
                title="GPU 및 실행 옵션"
                aside={
                  <span className={autosave.error ? "field-error" : "muted"} role="status">
                    {autosave.status}
                  </span>
                }
              >
                <div className="panel-body form-stack">
                  <p className="field-help">
                    이 탭의 설정은 변경하면 자동 저장되고 바로 적용됩니다. App 이름·환경 (Environment)·VRAM 모드는 동기화 ·
                    배포 탭의 {primaryDeployLabel} 후에, ComfyUI 웹 GPU·웹 ComfyUI FAST 모드는 다음 ComfyUI 시작 또는{" "}
                    {primaryDeployLabel} 때 배포된 앱에 반영됩니다.
                  </p>
                  {status?.autoscaler?.state === "failed" && status.autoscaler.message && (
                    <p className="field-error" role="alert">
                      {status.autoscaler.message}
                    </p>
                  )}
                  <div className="modal-form-grid">
                    <label className="field">
                      작업 워커 GPU
                      <select
                        value={draft.worker_gpu}
                        onChange={(event) => updateDraft({ worker_gpu: event.target.value })}
                      >
                        {gpuProfiles.map((profile) => (
                          <option key={profile.id} value={profile.id}>
                            {profile.label} · {profile.vram_gib}GB · GPU {formatUsd(profile.usd_per_hour)}/시간
                          </option>
                        ))}
                      </select>
                      {workerGpuMeta && (
                        <span className="field-help">
                          컨테이너 예상 비용 약 {formatUsd(status?.cost?.worker?.container_per_hour ?? workerGpuMeta.usd_per_hour)}/시간
                        </span>
                      )}
                    </label>
                    <label className="field">
                      ComfyUI 웹 GPU
                      <select
                        value={draft.web_gpu}
                        onChange={(event) => updateDraft({ web_gpu: event.target.value })}
                      >
                        {gpuProfiles.map((profile) => (
                          <option key={profile.id} value={profile.id}>
                            {profile.label} · {profile.vram_gib}GB · GPU {formatUsd(profile.usd_per_hour)}/시간
                          </option>
                        ))}
                      </select>
                      {webGpuMeta && (
                        <span className="field-help">
                          웹+워커 동시 실행 예상 약 {formatUsd(status?.cost?.combined_container_per_hour)}/시간
                        </span>
                      )}
                    </label>
                  </div>
                  <div className="modal-form-grid-4">
                    <label className="field">
                      VRAM 모드
                      <select
                        value={draft.vram_mode}
                        onChange={(event) =>
                          updateDraft({ vram_mode: event.target.value as ModalVramMode })
                        }
                      >
                        <option value="highvram">HIGH_VRAM</option>
                        <option value="lowvram">LOW_VRAM</option>
                        <option value="novram">NO_VRAM</option>
                        <option value="auto">자동 (DynamicVRAM)</option>
                      </select>
                    </label>
                    <label className="field">
                      유휴 자동 종료 (초)
                      <input
                        type="number"
                        min={2}
                        max={1200}
                        step={1}
                        value={draft.scaledown_window_seconds}
                        onChange={(event) =>
                          updateDraft({ scaledown_window_seconds: event.target.value })
                        }
                      />
                    </label>
                    <label className="field">
                      최대 병렬 GPU 워커
                      <input
                        type="number"
                        min={1}
                        max={10}
                        step={1}
                        value={draft.max_concurrency}
                        onChange={(event) => updateDraft({ max_concurrency: event.target.value })}
                      />
                    </label>
                    <label className="field">
                      컨테이너 시작 재시도
                      <input
                        type="number"
                        min={0}
                        max={10}
                        step={1}
                        value={draft.container_start_max_retries}
                        onChange={(event) =>
                          updateDraft({ container_start_max_retries: event.target.value })
                        }
                      />
                    </label>
                  </div>
                  <div className="modal-form-grid">
                    <label className="field">
                      상태 갱신 주기 (초)
                      <input
                        type="number"
                        min={2}
                        max={60}
                        step={1}
                        value={draft.status_refresh_seconds}
                        onChange={(event) =>
                          updateDraft({ status_refresh_seconds: event.target.value })
                        }
                      />
                    </label>
                    <div className="setting-row">
                      <div>
                        <strong>웹 ComfyUI FAST 모드</strong>
                        <p>수동 웹 ComfyUI 시작 시 --fast 옵션을 적용합니다.</p>
                      </div>
                      <Toggle
                        label="웹 ComfyUI FAST 모드"
                        checked={draft.web_fast}
                        disabled={savingPatch?.web_fast !== undefined}
                        onChange={(web_fast) => updateDraft({ web_fast }, true)}
                      />
                    </div>
                  </div>
                  {toggleSaveError("web_fast") && (
                    <p className="field-error" role="alert">
                      웹 ComfyUI FAST 모드 설정을 저장하지 못했습니다: {toggleSaveError("web_fast")}
                    </p>
                  )}
                  {draftValidation && (
                    <p className="field-error" role="alert">
                      {draftValidation}
                    </p>
                  )}
                  <div className="comfy-runtime-actions">
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!!pending}
                      onClick={() => void refreshStatus(true, undefined, true)}
                    >
                      <RefreshCw size={15} />
                      상태 새로고침
                    </button>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!!pending || !status?.settings.enabled || !status?.connected || webState?.state === "running"}
                      onClick={() =>
                        void runAction("web-start", "web/start", {}, "Modal ComfyUI 웹 시작을 요청했습니다.")
                      }
                    >
                      <Play size={15} />
                      ComfyUI 시작
                    </button>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!webState?.url}
                      onClick={() =>
                        webState?.url && window.open(webState.url, "_blank", "noopener,noreferrer")
                      }
                    >
                      <ExternalLink size={15} />
                      ComfyUI 접속
                    </button>
                    {(webState?.state === "running" || webState?.state === "starting" || webState?.deployed) && (
                      <button
                        type="button"
                        className="button danger"
                        disabled={!!pending}
                        onClick={() =>
                          void runAction("web-stop", "web/stop", {}, "Modal ComfyUI 웹 종료를 요청했습니다.")
                        }
                      >
                        <Square size={14} />
                        ComfyUI 완전 종료
                      </button>
                    )}
                    <button
                      type="button"
                      className="button secondary"
                      disabled={
                        !!pending ||
                        !status?.settings.enabled ||
                        !status?.connected ||
                        status?.probe?.state === "running"
                      }
                      onClick={() =>
                        void runAction(
                          "probe",
                          "probe",
                          {},
                          "작업 워커 GPU 연결 테스트를 시작했습니다. (유료 진단 기능)",
                        )
                      }
                    >
                      <Zap size={15} />
                      {status?.probe?.state === "running" ? "테스트 중…" : "GPU 연결 테스트"}
                    </button>
                  </div>
                  <p className="field-help">
                    GPU 연결 테스트는 선택한 작업 워커 GPU를 잠시 켜서 CUDA와 SageAttention 실행을 확인하는 유료 진단 기능입니다.
                  </p>
                  {status?.probe?.state && status.probe.state !== "idle" && (
                    <p
                      className={status.probe.state === "failed" ? "field-error" : "field-help"}
                      role="status"
                    >
                      진단 상태: {status.probe.message}
                    </p>
                  )}
                </div>
              </Panel>

              <section className="install-console" aria-label="Modal CMD 실행 로그">
                <button
                  type="button"
                  className="install-console-toggle"
                  aria-expanded={logOpen}
                  aria-controls="modal-console-output"
                  onClick={() => setLogOpen((open) => !open)}
                >
                  <Terminal size={16} />
                  <span className="install-console-name">Modal CMD</span>
                  <span className="install-console-mode">실행 로그</span>
                  <span className="modal-console-count">{filteredLogs.length}줄</span>
                  {logOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                </button>
                {logOpen && (
                  <>
                    <div className="modal-log-toolbar">
                      <div className="modal-console-filters" role="group" aria-label="로그 필터">
                        {(
                          [
                            ["all", "전체"],
                            ["web", "ComfyUI 웹"],
                            ["jobs", "생성·큐"],
                            ["sync", "동기화·배포"],
                            ["diagnostic", "진단"],
                          ] as const
                        ).map(([key, label]) => (
                          <button
                            key={key}
                            type="button"
                            className={`modal-console-pill${logFilter === key ? " active" : ""}`}
                            aria-pressed={logFilter === key}
                            onClick={() => setLogFilter(key)}
                          >
                            {label}
                          </button>
                        ))}
                      </div>
                      <div className="modal-console-actions">
                        <button
                          type="button"
                          className={`modal-console-btn${logAutoScroll ? " active" : ""}`}
                          aria-pressed={logAutoScroll}
                          onClick={() => setLogAutoScroll((prev) => !prev)}
                        >
                          <span className="modal-console-dot" aria-hidden="true" />
                          자동 스크롤
                        </button>
                        <button type="button" className="modal-console-btn" onClick={() => void refreshLogs()}>
                          <RefreshCw size={13} />
                          새로고침
                        </button>
                        <button
                          type="button"
                          className="modal-console-btn"
                          onClick={() => {
                            const text = filteredLogs
                              .map((line) => `${line.time ? `[${formatLogTime(line.time)}] ` : ""}${line.message}`)
                              .join("\n");
                            void navigator.clipboard?.writeText(text);
                            notify("로그를 복사했습니다.");
                          }}
                        >
                          <Copy size={13} />
                          복사
                        </button>
                        <button
                          type="button"
                          className="modal-console-btn"
                          onClick={() => setLogClearedBefore(Date.now() / 1000)}
                        >
                          <Trash2 size={13} />
                          비우기
                        </button>
                      </div>
                    </div>
                    <div
                      id="modal-console-output"
                      className="install-console-output"
                      ref={logRef}
                      role="region"
                      aria-label="Modal CMD 출력"
                      tabIndex={0}
                      onScroll={(event) => {
                        const el = event.currentTarget;
                        setLogAutoScroll(el.scrollHeight - el.scrollTop - el.clientHeight < 48);
                      }}
                    >
                      {logsBusy && <p className="install-console-empty">Modal 로그를 불러오는 중…</p>}
                      {logNotices.map((notice) => (
                        <p
                          key={`${notice.level}-${notice.message}`}
                          className={notice.level === "error" ? "install-console-error" : "install-console-empty"}
                        >
                          {notice.message}
                        </p>
                      ))}
                      {filteredLogs.length ? (
                        filteredLogs.map((line, index) => (
                          <p key={`${line.time ?? 0}-${index}`}>
                            {line.time ? (
                              <span className="modal-log-time">[{formatLogTime(line.time)}]</span>
                            ) : null}
                            {line.message}
                          </p>
                        ))
                      ) : logsBusy || logNotices.length ? null : (
                        <p className="install-console-empty">표시할 Modal 로그가 없습니다.</p>
                      )}
                    </div>
                  </>
                )}
              </section>
            </>
          )}
        </div>
      )}

      {tab === "sync" && (
        <div
          id="modal-runtime-panel-sync"
          role="tabpanel"
          aria-labelledby="modal-runtime-tab-sync"
          className="stack"
        >
          {modalBlockedBanner}
          <Panel
            title="앱 · Custom Node 배포"
            aside={
              deployment?.state === "running" ? (
                <Badge tone="lavender">배포 중</Badge>
              ) : undefined
            }
          >
            <div className="panel-body form-stack">
              <p className="field-help">
                작업 App과 웹 App의 코드 및 Custom Node 환경을 배포합니다. 저장된 Civitai API 키는
                배포 시 Modal Secret(soya-civitai)에 자동 동기화됩니다.
              </p>
              <div className="modal-version-box">
                <div className="modal-progress-head">
                  <strong>배포 버전 비교</strong>
                  <Badge tone={deployVersionTone}>
                    {deployVersion?.state === "unknown" || !deployVersion ? "확인 전" : deployVersionLabel}
                  </Badge>
                </div>
                <p className="field-help">
                  현재 프로그램 기준: ComfyUI {deployVersion?.expected?.comfy_version || "-"}
                  {deployVersion?.expected?.fingerprint
                    ? ` · ${deployVersion.expected.fingerprint.slice(0, 8)}`
                    : ""}
                </p>
                {deployVersion?.deployed && (
                  <p className="field-help">
                    계정 배포 상태: ComfyUI {deployVersion.deployed.comfy_version || "-"}
                    {deployVersion.deployed.fingerprint
                      ? ` · ${deployVersion.deployed.fingerprint.slice(0, 8)}`
                      : ""}
                    {deployVersion.deployed.deployed_at
                      ? ` · ${new Date(deployVersion.deployed.deployed_at).toLocaleString("ko-KR")}`
                      : ""}
                  </p>
                )}
                {!!deployVersion?.reasons?.length && (
                  <p className="field-error">{deployVersion.reasons.join(" · ")}</p>
                )}
              </div>
              {customNodes?.summary && (
                <div className="modal-metrics-grid">
                  <div className="modal-metric-card">
                    <small>Manifest 노드</small>
                    <strong>{customNodes.summary.manifest ?? 0}개</strong>
                  </div>
                  <div className="modal-metric-card">
                    <small>추가 Git 노드</small>
                    <strong>{customNodes.summary.git ?? 0}개</strong>
                  </div>
                  <div className="modal-metric-card">
                    <small>로컬 복사 노드</small>
                    <strong>
                      {customNodes.summary.local ?? 0}개 ({bytes(customNodes.summary.local_bytes || 0)})
                    </strong>
                  </div>
                  <div className="modal-metric-card">
                    <small>제외 / 경고</small>
                    <strong>
                      {customNodes.summary.skipped ?? 0} / {customNodes.summary.warning ?? 0}
                    </strong>
                  </div>
                </div>
              )}
              {customNodesError && <p className="field-error">{customNodesError}</p>}
              {((customNodes?.warnings?.length ?? 0) > 0 || (customNodes?.skipped?.length ?? 0) > 0) && (
                <details>
                  <summary>제외 항목 및 경고 상세</summary>
                  <ul className="modal-details-list">
                    {customNodes?.skipped?.map((item) => (
                      <li key={`skip-${item.name}`}>제외: {item.name} — {item.reason}</li>
                    ))}
                    {customNodes?.warnings?.map((warn, idx) => (
                      <li key={`warn-${idx}`}>경고: {warn}</li>
                    ))}
                  </ul>
                </details>
              )}
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button primary"
                  disabled={!!pending || !status?.settings.enabled || !status?.connected || deployment?.state === "running"}
                  onClick={() => setRedeployConfirm("redeploy")}
                >
                  {primaryDeployLabel}
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={!!pending || !status?.settings.enabled || !status?.connected || deployment?.state === "running"}
                  onClick={() => setRedeployConfirm("custom_nodes")}
                >
                  Custom Node 포함 재배포
                </button>
                <button type="button" className="button secondary" onClick={() => void loadCustomNodes()}>
                  <RefreshCw size={15} />
                  인벤토리 새로고침
                </button>
              </div>
              {deployment && deployment.state !== "idle" && (
                <div className="modal-progress-box">
                  <div className="modal-progress-head">
                    <strong>{deployment.message || "Modal 배포 진행"}</strong>
                    <span className="modal-progress-meta">
                      <OperationStateBadge state={deployment.state} />
                      {formatElapsed(deployment.elapsed_seconds)}
                    </span>
                  </div>
                  <ol className="modal-deploy-steps" aria-label="배포 단계">
                    {deployPhaseOrder.map((phase, idx) => {
                      const activeIndex = deployment.phase
                        ? deployPhaseOrder.indexOf(deployment.phase as (typeof deployPhaseOrder)[number])
                        : -1;
                      const done = deployment.state === "completed" || (activeIndex > -1 && idx < activeIndex);
                      const active = deployment.state === "running" && phase === deployment.phase;
                      return (
                        <li
                          key={phase}
                          className={done ? "done" : active ? "active" : undefined}
                        >
                          {idx + 1}. {modalDeploymentPhaseLabels[phase]}
                        </li>
                      );
                    })}
                  </ol>
                  <OperationProgress
                    label="Modal 배포 진행"
                    state={deployment.state}
                    max={deployPhaseOrder.length}
                    value={
                      deployment.state === "completed"
                        ? deployPhaseOrder.length
                        : Math.max(
                            0,
                            deployPhaseOrder.indexOf(
                              (deployment.phase || "inventory") as (typeof deployPhaseOrder)[number],
                            ) + 1,
                          )
                    }
                  />
                  {deployment.logs && deployment.logs.length > 0 && (
                    <div className="install-console">
                      <div className="install-console-output" role="log" aria-label="배포 로그" tabIndex={0}>
                        {deployment.logs.map((line, index) => (
                          <p key={`${line.time ?? 0}-${index}`}>{line.message}</p>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </Panel>

          <Panel title="원격 모델 인벤토리">
            <div className="panel-body form-stack">
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button secondary"
                  disabled={inventoryBusy || !inventoryCanQuery}
                  onClick={() => void queryModelInventory()}
                >
                  <RefreshCw size={15} />
                  {inventoryBusy ? "조회 중…" : "원격 모델 조회"}
                </button>
                <button
                  type="button"
                  className="button danger"
                  disabled={Boolean(orphanCleanupBlockedReason)}
                  aria-describedby={orphanCleanupBlockedReason ? "modal-orphan-cleanup-reason" : undefined}
                  onClick={() => void previewOrphanCleanup()}
                >
                  <Trash2 size={15} />
                  미관리(Orphan) 모델 정리{inventory?.orphans.length ? ` (${inventory.orphans.length})` : ""}
                </button>
              </div>
              {orphanCleanupBlockedReason && !inventoryError && (
                <p className="field-help" id="modal-orphan-cleanup-reason">
                  {orphanCleanupBlockedReason}
                </p>
              )}
              {inventoryError && (
                <p className="field-error" id="modal-orphan-cleanup-reason">
                  {inventoryError}
                </p>
              )}
              {inventory && (inventory.summary.lora_sync_managed || 0) > 0 && (
                <p className="field-help">
                  LoRA 동기화가 관리하는 원격 LoRA 파일 {inventory.summary.lora_sync_managed}개는 미관리 대상에서
                  제외했습니다. 해당 파일은 LoRA 동기화 탭에서 정리하세요.
                </p>
              )}
              {inventory && (
                <>
                  <div className="modal-metrics-grid">
                    <div className="modal-metric-card">
                      <small>기대 / 존재</small>
                      <strong>
                        {inventory.summary.expected} / {inventory.summary.present}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>누락 / 용량 불일치</small>
                      <strong>
                        {inventory.summary.missing} / {inventory.summary.size_mismatch}
                      </strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>미관리 (Orphan)</small>
                      <strong>{inventory.summary.orphans}개</strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>Volume 용량</small>
                      <strong>
                        {bytes((inventory.summary.model_bytes || 0) + (inventory.summary.lora_bytes || 0))}
                      </strong>
                    </div>
                  </div>
                  <div className="modal-filter-pills" role="group" aria-label="모델 인벤토리 필터">
                    {(
                      [
                        ["problems", "문제 항목"],
                        ["all", "전체"],
                        ["orphans", "미관리"],
                        ["present", "정상"],
                      ] as const
                    ).map(([key, label]) => (
                      <button
                        key={key}
                        type="button"
                        className={`modal-filter-pill${inventoryFilter === key ? " active" : ""}`}
                        onClick={() => setInventoryFilter(key)}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                  {inventoryRows.length ? (
                    <div className="modal-inventory-list">
                      {inventoryRows.map((item) => (
                        <div className="modal-inventory-row" key={`${item.kind}-${item.path}`}>
                          <div className="modal-inventory-copy">
                            <strong>{item.id || item.path}</strong>
                            <small>
                              {item.kind === "lora" ? "loras Volume" : "models Volume"} · {item.path}
                            </small>
                          </div>
                          <Badge
                            tone={
                              item.state === "orphan"
                                ? "lavender"
                                : item.state === "missing" || !item.size_match
                                  ? "rose"
                                  : "green"
                            }
                          >
                            {item.state === "orphan"
                              ? "미관리"
                              : item.state === "missing"
                                ? "누락"
                                : !item.size_match
                                  ? "용량 불일치"
                                  : "정상"}
                          </Badge>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <Empty title="표시할 항목이 없습니다">다른 필터를 선택하세요.</Empty>
                  )}
                </>
              )}
            </div>
          </Panel>

          <Panel title="워크플로우 동기화 현황">
            <div className="panel-body form-stack">
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button secondary"
                  disabled={workflowsBusy || !status?.settings.enabled || !status?.connected}
                  onClick={() => void loadWorkflows(true)}
                >
                  <RefreshCw size={15} />
                  {workflowsBusy ? "조회 중…" : "워크플로우 동기화 조회"}
                </button>
                <button
                  type="button"
                  className="button primary"
                  disabled={
                    !!pending ||
                    !selectedWorkflows.size ||
                    !status?.settings.enabled ||
                    !status?.connected ||
                    installState?.state === "running"
                  }
                  onClick={() => void startWorkflowSync()}
                >
                  <Upload size={15} />
                  선택 워크플로우·모델 동기화 ({selectedWorkflows.size})
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={workflowsBusy}
                  onClick={() => void loadWorkflows(false)}
                >
                  목록 새로고침
                </button>
              </div>
              {installState && installState.state !== "idle" && <InstallProgressBox install={installState} />}
              {workflowsCheckedAt && (
                <p className="field-help">
                  최근 원격 조회: {new Date(workflowsCheckedAt).toLocaleTimeString("ko-KR", { hour12: false })}
                </p>
              )}
              {workflowsError && <p className="field-error">{workflowsError}</p>}
              {workflowCatalogError && <p className="field-error">{workflowCatalogError}</p>}
              <SettingsTabs
                id="modal-workflow-category"
                label="워크플로우 분류"
                values={workflowCategoryTabs}
                value={workflowCategory}
                onChange={(next) => {
                  setWorkflowCategory(next as WorkflowTab);
                  setWorkflowGroupFilter("");
                }}
              />
              <div className="resource-toolbar">
                <label className="search-field">
                  <Search size={16} />
                  <input
                    aria-label="워크플로우 검색"
                    placeholder="워크플로우 파일명 검색"
                    value={workflowQuery}
                    onChange={(event) => setWorkflowQuery(event.target.value)}
                  />
                </label>
                <select
                  aria-label={`${workflowCategoryGroupLabel} 필터`}
                  value={activeWorkflowGroup?.id || ""}
                  onChange={(event) => setWorkflowGroupFilter(event.target.value)}
                >
                  <option value="">모든 {workflowCategoryGroupLabel}</option>
                  {workflowCategoryGroups.map((group) => (
                    <option key={group.id} value={group.id}>
                      {group.name}
                    </option>
                  ))}
                </select>
                <div className="modal-filter-pills" role="group" aria-label="동기화 상태 필터">
                  {(
                    [
                      ["all", "전체"],
                      ["synced", "동기화 완료"],
                      ["different", "내용 다름"],
                      ["missing", "Modal에 없음"],
                      ["invalid", "원격 오류"],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={`modal-filter-pill${workflowFilter === key ? " active" : ""}`}
                      onClick={() => setWorkflowFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>
              </div>
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button secondary"
                  disabled={!visibleWorkflows.length}
                  onClick={() =>
                    setSelectedWorkflows((prev) => {
                      const next = new Set(prev);
                      for (const item of visibleWorkflows) next.add(item.id);
                      return next;
                    })
                  }
                >
                  현재 목록 전체 선택
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={!selectedWorkflows.size}
                  onClick={() => setSelectedWorkflows(new Set())}
                >
                  선택 해제
                </button>
              </div>
              {visibleWorkflows.length ? (
                <div className="modal-checklist">
                  {visibleWorkflows.map((item) => {
                    const checked = selectedWorkflows.has(item.id);
                    return (
                      <label className="modal-checklist-row" key={item.id}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setSelectedWorkflows((prev) => {
                              const next = new Set(prev);
                              if (next.has(item.id)) next.delete(item.id);
                              else next.add(item.id);
                              return next;
                            })
                          }
                        />
                        <div className="modal-checklist-copy">
                          <strong>{item.source_name}</strong>
                          <small>
                            모델 {item.model_count}개 · {bytes(item.size_bytes)}
                          </small>
                        </div>
                        {item.sync_state && (
                          <SyncStateBadge
                            state={item.sync_state}
                            label={modalSyncStateLabels[item.sync_state] || item.sync_state}
                          />
                        )}
                      </label>
                    );
                  })}
                </div>
              ) : (
                <Empty title="표시할 워크플로우가 없습니다">
                  {!workflowCatalog && workflows.length > 0 && workflowCategory !== "미분류"
                    ? "워크플로우 분류를 불러오지 못해 모든 워크플로우를 미분류 탭에 표시합니다."
                    : "워크플로우 관리에서 워크플로우를 설치하거나 검색 조건을 변경하세요."}
                </Empty>
              )}
            </div>
          </Panel>
        </div>
      )}

      {tab === "loras" && (
        <div
          id="modal-runtime-panel-loras"
          role="tabpanel"
          aria-labelledby="modal-runtime-tab-loras"
          className="stack"
        >
          {modalBlockedBanner}
          <Panel
            title="LoRA 동기화"
            aside={
              loraRemoteLoaded && loraCatalog?.counts ? (
                <Badge tone="lavender">전체 {loraCatalog.counts.all ?? 0}개</Badge>
              ) : undefined
            }
          >
            <div className="panel-body form-stack">
              <p className="field-help">
                업로드는 현재 사용본을 추가·갱신하고, 동기화는 업로드 후 원격에서 빠진 파일을 정리합니다.
                원격 삭제는 로컬 파일을 건드리지 않습니다.
              </p>
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button secondary"
                  disabled={loraBusy || !status?.settings.enabled || !status?.connected}
                  onClick={() => void loadLoras(true)}
                >
                  <RefreshCw size={15} />
                  {loraBusy ? "조회 중…" : "전체 상태 조회"}
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={loraBusy || !selectedLoras.size || loraOperation?.state === "running"}
                  onClick={() => void startLoraAction("upload")}
                >
                  <Upload size={15} />
                  선택 업로드 ({selectedLoras.size})
                </button>
                <button
                  type="button"
                  className="button primary"
                  disabled={loraBusy || !selectedLoras.size || loraOperation?.state === "running"}
                  onClick={() => void startLoraAction("sync")}
                >
                  <RefreshCw size={15} />
                  선택 동기화 ({selectedLoras.size})
                </button>
                <button
                  type="button"
                  className="button danger"
                  disabled={loraBusy || !selectedLoras.size || loraOperation?.state === "running"}
                  onClick={() => {
                    setLoraDeleteError("");
                    setLoraDeleteConfirm(true);
                  }}
                >
                  <Trash2 size={15} />
                  원격 삭제 ({selectedLoras.size})
                </button>
              </div>
              {loraError && <p className="field-error">{loraError}</p>}
              <SettingsTabs
                id="modal-lora-category"
                label="LoRA 분류"
                values={loraCategoryTabs}
                value={loraCategory}
                onChange={(next) => setLoraCategory(next as LoraCategoryTab)}
              />
              <div className="resource-toolbar">
                <label className="search-field">
                  <Search size={16} />
                  <input
                    aria-label="LoRA 검색"
                    placeholder="이름, 캐릭터, 트리거 검색"
                    value={loraQuery}
                    onChange={(event) => setLoraQuery(event.target.value)}
                  />
                </label>
                <div className="modal-filter-pills" role="group" aria-label="LoRA 상태 필터">
                  {(
                    [
                      ["all", "전체"],
                      ["synced", "동기화 완료"],
                      ["update", "업데이트 필요"],
                      ["local_only", "로컬만"],
                      ["remote_only", "원격만"],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      className={`modal-filter-pill${loraFilter === key ? " active" : ""}`}
                      onClick={() => setLoraFilter(key)}
                    >
                      {label}
                      {loraCatalog?.counts?.[key] !== undefined ? ` ${loraCatalog.counts[key]}` : ""}
                    </button>
                  ))}
                </div>
              </div>
              <div className="comfy-runtime-actions">
                <button
                  type="button"
                  className="button secondary"
                  disabled={!visibleLoras.length}
                  onClick={() =>
                    setSelectedLoras((prev) => {
                      const next = new Set(prev);
                      for (const item of visibleLoras) next.add(item.key);
                      return next;
                    })
                  }
                >
                  현재 목록 전체 선택
                </button>
                <button
                  type="button"
                  className="button secondary"
                  disabled={!selectedLoras.size}
                  onClick={() => setSelectedLoras(new Set())}
                >
                  선택 해제
                </button>
              </div>
              {visibleLoras.length ? (
                <div className="modal-checklist">
                  {visibleLoras.map((item) => {
                    const checked = selectedLoras.has(item.key);
                    return (
                      <label className="modal-checklist-row" key={item.key}>
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setSelectedLoras((prev) => {
                              const next = new Set(prev);
                              if (next.has(item.key)) next.delete(item.key);
                              else next.add(item.key);
                              return next;
                            })
                          }
                        />
                        <div className="modal-checklist-copy">
                          <strong>{item.display_name || item.name}</strong>
                          <small>
                            {item.display_subtitle || item.subtitle} · 파일 {item.file_count}개 ·{" "}
                            {bytes(item.size_bytes)}
                          </small>
                        </div>
                        <SyncStateBadge
                          state={item.sync_state}
                          label={modalLoraStateLabels[item.sync_state] || item.sync_state}
                        />
                      </label>
                    );
                  })}
                </div>
              ) : (
                <Empty title="표시할 LoRA가 없습니다">
                  {loraBusy ? "LoRA 목록을 불러오는 중입니다…" : "다른 분류 탭이나 필터를 선택하세요."}
                </Empty>
              )}
              {loraOperation && loraOperation.state !== "idle" && (
                <div className="modal-progress-box">
                  <div className="modal-progress-head">
                    <strong>{loraOperation.message || "LoRA 작업 진행"}</strong>
                    <span className="modal-progress-meta">
                      <OperationStateBadge state={loraOperation.state} />
                      {formatElapsed(loraOperation.elapsed_seconds)}
                    </span>
                  </div>
                  <OperationProgress
                    label="Modal LoRA 작업 진행"
                    state={loraOperation.state}
                    max={Math.max(1, loraOperation.progress?.total_bytes || 1)}
                    value={
                      loraOperation.progress?.total_bytes
                        ? loraOperation.progress.completed_bytes || 0
                        : undefined
                    }
                  />
                  {loraOperation.logs && loraOperation.logs.length > 0 && (
                    <div className="install-console">
                      <div className="install-console-output" role="log" aria-label="LoRA 작업 로그" tabIndex={0}>
                        {loraOperation.logs.map((line, index) => (
                          <p key={`${line.time ?? 0}-${index}`}>{line.message}</p>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </Panel>
        </div>
      )}

      {redeployConfirm && (
        <Modal
          title={redeployConfirm === "custom_nodes" ? "Custom Node 포함 재배포" : primaryDeployLabel}
          onClose={() => setRedeployConfirm(null)}
          backgroundable={false}
          closeOnBackdrop={false}
        >
          <div className="form-stack">
            <p>
              {redeployConfirm === "custom_nodes"
                ? "로컬 Custom Node 인벤토리를 반영해 Modal 이미지를 강제 빌드하고 작업 App과 웹 App을 재배포할까요?"
                : "Modal 작업 App과 웹 App을 배포할까요? 동기화된 워크플로우·모델 Volume은 유지됩니다."}
            </p>
            <p className="field-help">
              배포가 완료되면 비용 안전을 위해 웹 App은 자동으로 종료됩니다.
            </p>
            <div className="modal-actions">
              <button type="button" className="button secondary" onClick={() => setRedeployConfirm(null)}>
                취소
              </button>
              <button
                type="button"
                className="button primary"
                onClick={() => {
                  const kind = redeployConfirm;
                  setRedeployConfirm(null);
                  setTab("sync");
                  void runAction(
                    kind,
                    kind === "custom_nodes" ? "custom-nodes/sync" : "redeploy",
                    {},
                    kind === "custom_nodes"
                      ? "Custom Node 포함 재배포를 시작했습니다."
                      : `${primaryDeployLabel}를 시작했습니다.`,
                  );
                }}
              >
                {redeployConfirm === "custom_nodes" ? "재배포 시작" : "배포 시작"}
              </button>
            </div>
          </div>
        </Modal>
      )}

      {logoutConfirm && (
        <Modal
          title="Modal 계정 로그아웃"
          onClose={() => {
            if (pending !== "disconnect") setLogoutConfirm(false);
          }}
          closeDisabled={pending === "disconnect"}
          working={pending === "disconnect"}
          backgroundable={false}
          closeOnBackdrop={false}
        >
          <div className="form-stack">
            <p>
              프로필 <strong>{draft?.profile.trim() || status?.settings.profile || "soya-comfy"}</strong>의
              저장된 Modal 로그인 토큰을 이 PC에서 제거할까요?
            </p>
            <p className="field-help">
              Modal 클라우드 계정의 배포 앱이나 Volume 데이터는 삭제되지 않으며, 다른 프로필도 유지됩니다.
            </p>
            <div className="modal-actions">
              <button
                type="button"
                className="button secondary"
                disabled={pending === "disconnect"}
                onClick={() => setLogoutConfirm(false)}
              >
                취소
              </button>
              <button
                type="button"
                className="button danger"
                disabled={pending === "disconnect"}
                onClick={() => void confirmLogout()}
              >
                <LogOut size={15} />
                {pending === "disconnect" ? "로그아웃 중…" : "로그아웃"}
              </button>
            </div>
          </div>
        </Modal>
      )}

      {cleanupDialog && (
        <Modal
          title="미관리(Orphan) 모델 정리"
          onClose={() => {
            if (!cleanupDialog.busy) setCleanupDialog(null);
          }}
          closeDisabled={cleanupDialog.busy}
          working={cleanupDialog.busy}
          backgroundable={false}
        >
          <div className="form-stack">
            {cleanupDialog.busy && !cleanupDialog.plan && (
              <p role="status">삭제 가능한 원격 파일을 확인하는 중…</p>
            )}
            {cleanupDialog.plan && (
              <>
                <p>
                  삭제 승인 대상: 모델 {cleanupDialog.plan.approved_models.length}개 · LoRA{" "}
                  {cleanupDialog.plan.approved_loras.length}개
                </p>
                {cleanupDialog.plan.rejected.length > 0 && (
                  <details>
                    <summary>보호되어 제외된 항목 ({cleanupDialog.plan.rejected.length}개)</summary>
                    <ul className="modal-details-list">
                      {cleanupDialog.plan.rejected.map((item) => (
                        <li key={`${item.kind}-${item.path}`}>
                          {item.path} — {item.reason}
                        </li>
                      ))}
                    </ul>
                  </details>
                )}
              </>
            )}
            {cleanupDialog.error && (
              <p className="field-error" role="alert">
                {cleanupDialog.error}
              </p>
            )}
            <div className="modal-actions">
              <button
                type="button"
                className="button secondary"
                disabled={cleanupDialog.busy}
                onClick={() => setCleanupDialog(null)}
              >
                취소
              </button>
              <button
                type="button"
                className="button danger"
                disabled={
                  cleanupDialog.busy ||
                  !cleanupDialog.plan ||
                  (cleanupDialog.plan.approved_models.length === 0 &&
                    cleanupDialog.plan.approved_loras.length === 0)
                }
                onClick={() => void confirmOrphanCleanup()}
              >
                <Trash2 size={15} />
                {cleanupDialog.busy ? "삭제 중…" : "삭제 실행"}
              </button>
            </div>
          </div>
        </Modal>
      )}

      {loraDeleteConfirm && (
        <Modal
          title="원격 LoRA 삭제"
          onClose={() => {
            if (!loraBusy) closeLoraDeleteConfirm();
          }}
          closeDisabled={loraBusy}
          working={loraBusy}
          backgroundable={false}
        >
          <div className="form-stack">
            <p>
              선택한 <strong>{selectedLoras.size}개</strong> 항목을 Modal Volume에서 삭제할까요?
            </p>
            <p className="field-help">로컬 PC의 LoRA 파일은 삭제되지 않습니다.</p>
            {loraDeleteError && (
              <p className="field-error" role="alert">
                {loraDeleteError}
              </p>
            )}
            <div className="modal-actions">
              <button
                type="button"
                className="button secondary"
                disabled={loraBusy}
                onClick={closeLoraDeleteConfirm}
              >
                취소
              </button>
              <button
                type="button"
                className="button danger"
                disabled={loraBusy || !selectedLoras.size}
                onClick={() => void startLoraAction("delete")}
              >
                <Trash2 size={15} />
                {loraBusy ? "삭제 중…" : "원격 삭제"}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
