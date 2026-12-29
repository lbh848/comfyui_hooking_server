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
  Save,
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
  formatModalBillingNote,
  formatModalRuntimeLogError,
  formatUsd,
  modalDeploymentPhaseLabels,
  modalLoraStateLabels,
  modalRequest,
  modalSyncStateLabels,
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
  type ModalRuntimeLogsResponse,
  type ModalSettingsPayload,
  type ModalStatusResponse,
  type ModalVramMode,
  type ModalWorkflowItem,
} from "./modalRuntime";
import { useUnsavedChanges } from "./unsavedChanges";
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

function workflowSyncBadgeTone(state?: string): "green" | "rose" | "neutral" | "lavender" {
  if (state === "synced") return "green";
  if (state === "different" || state === "invalid") return "rose";
  if (state === "missing") return "lavender";
  return "neutral";
}

function loraStateBadgeTone(state: string): "green" | "rose" | "neutral" | "lavender" {
  if (state === "synced") return "green";
  if (state === "update") return "rose";
  if (state === "local_only" || state === "remote_only") return "lavender";
  return "neutral";
}

export function ModalRuntimePage({ notify }: { notify: (message: string) => void }) {
  const pageVisible = usePageVisible();
  const [tab, setTab] = useState<TabId>("runtime");
  const [status, setStatus] = useState<ModalStatusResponse | null>(null);
  const [draft, setDraft] = useState<EditableModalSettings | null>(null);
  const [savedSnapshot, setSavedSnapshot] = useState("");
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [message, setMessage] = useState("");
  const [pending, setPending] = useState("");
  const [enabledToggleSaving, setEnabledToggleSaving] = useState(false);
  const [loraToggleSaving, setLoraToggleSaving] = useState(false);

  // Billing amounts always come from status; the manual refresh (?refresh=1&volumes=1) only adds volume storage.
  const [volumeStorage, setVolumeStorage] = useState<{
    profile: string;
    storage: NonNullable<ModalBillingResponse["volume_storage"]>;
  } | null>(null);
  const [billingBusy, setBillingBusy] = useState(false);

  // Runtime Logs
  const [logs, setLogs] = useState<ModalLogLine[]>([]);
  const [logErrors, setLogErrors] = useState<string[]>([]);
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

  const draftDirty = draft !== null && savedSnapshot !== "" && JSON.stringify(draft) !== savedSnapshot;
  const draftValidation = draft ? validateSettings(draft) : "";

  useUnsavedChanges([
    {
      label: "Modal 실행 설정",
      dirty: draftDirty,
      busy: pending === "save",
      error: "",
      validation: draftValidation,
      page: "modal-runtime",
      pageTitle: "Modal 실행 관리",
      onReview: () => setTab("runtime"),
    },
  ]);

  const loadConfig = useCallback(async (signal?: AbortSignal) => {
    const data = await modalRequest<ModalConfigResponse>("config", undefined, signal);
    if (signal?.aborted) return;
    const nextDraft = toEditable(data.settings);
    setDraft(nextDraft);
    setSavedSnapshot(JSON.stringify(nextDraft));
  }, []);

  const refreshStatus = useCallback(
    async (includeRuntime = true, signal?: AbortSignal) => {
      const data = await modalRequest<ModalStatusResponse>(
        `status${includeRuntime ? "?runtime=1" : ""}`,
        undefined,
        signal,
      );
      if (signal?.aborted) return;
      setStatus(data);
      if (data.lora_operation) setLoraOperation(data.lora_operation);
      setDraft((prev) => {
        if (prev) return prev;
        const nextDraft = toEditable(data.settings);
        setSavedSnapshot(JSON.stringify(nextDraft));
        return nextDraft;
      });
      setError("");
    },
    [],
  );

  const refreshLogs = useCallback(async (signal?: AbortSignal) => {
    try {
      const data = await modalRequest<ModalRuntimeLogsResponse>("runtime/logs?entries=400", undefined, signal);
      if (signal?.aborted) return;
      setLogs(data.logs || []);
      setLogErrors((data.errors || []).map(formatModalRuntimeLogError));
    } catch (cause) {
      if (!signal?.aborted) {
        setLogErrors([cause instanceof Error ? cause.message : "로그를 불러오지 못했습니다."]);
      }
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

  const loadLoras = useCallback(async (includeRemote = false) => {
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
      if (includeRemote) notify("원격 LoRA 동기화 상태를 조회했습니다.");
    } catch (cause) {
      setLoraError(cause instanceof Error ? cause.message : "LoRA 목록을 불러오지 못했습니다.");
    } finally {
      setLoraBusy(false);
    }
  }, [notify]);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    void Promise.all([loadConfig(controller.signal), refreshStatus(true, controller.signal)])
      .catch((cause) => {
        if (!controller.signal.aborted) {
          setError(cause instanceof Error ? cause.message : "Modal 설정을 불러오지 못했습니다.");
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoading(false);
      });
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
    }
    prevAuthState.current = nextAuthState;
  }, [status?.auth?.state, notify]);

  useEffect(() => {
    if (!pageVisible || loading) return;
    if (!status?.settings?.enabled && !anyOperationRunning) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    const seconds = Math.max(2, Math.min(60, Number(status?.settings?.status_refresh_seconds || 5)));
    const tick = async () => {
      try {
        await refreshStatus(tab === "runtime" && Boolean(status?.settings?.enabled), controller.signal);
        if (tab === "runtime" && logOpen && status?.settings?.enabled) await refreshLogs(controller.signal);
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
  }, [pageVisible, loading, status?.settings?.enabled, status?.settings?.status_refresh_seconds, anyOperationRunning, tab, logOpen, loraOperation?.state, refreshStatus, refreshLogs]);

  // Load logs/tab-specific data on tab open.
  useEffect(() => {
    if (!pageVisible) return;
    if (tab === "runtime" && status?.settings?.enabled && logOpen && logs.length === 0) {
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
  }, [pageVisible, tab, status?.settings?.enabled, logOpen, logs.length, customNodes, workflows.length, loraCatalog, refreshLogs, loadCustomNodes, loadWorkflows, loadLoras]);

  useLayoutEffect(() => {
    if (logAutoScroll && logRef.current) {
      logRef.current.scrollTop = logRef.current.scrollHeight;
    }
  }, [logs.length, logFilter, logOpen, logAutoScroll]);

  function updateDraft(patch: Partial<EditableModalSettings>) {
    setDraft((prev) => (prev ? { ...prev, ...patch } : prev));
    setMessage("");
    setError("");
  }

  async function saveSettings() {
    if (!draft || pending || draftValidation) return;
    setPending("save");
    setError("");
    setMessage("");
    try {
      const payload = {
        modal_enabled: draft.enabled,
        modal_lora_enabled: draft.lora_enabled,
        modal_profile: draft.profile.trim(),
        modal_environment: draft.environment.trim(),
        modal_deployment_name: draft.deployment_name.trim(),
        modal_worker_gpu: draft.worker_gpu,
        modal_gpu: draft.worker_gpu,
        modal_web_gpu: draft.web_gpu,
        modal_vram_mode: draft.vram_mode,
        modal_model_source: draft.model_source,
        modal_max_concurrency: Number(draft.max_concurrency),
        modal_monthly_credit_usd: Number(draft.monthly_credit_usd),
        modal_scaledown_window_seconds: Number(draft.scaledown_window_seconds),
        modal_status_refresh_seconds: Number(draft.status_refresh_seconds),
        modal_container_start_max_retries: Number(draft.container_start_max_retries),
        modal_web_fast: draft.web_fast,
      };
      const data = await modalRequest<ModalConfigResponse>("config", payload);
      const nextDraft = toEditable(data.settings);
      setDraft(nextDraft);
      setSavedSnapshot(JSON.stringify(nextDraft));
      setMessage("Modal 설정을 저장하고 적용했습니다.");
      notify("Modal 설정을 저장했습니다.");
      await refreshStatus(true);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "Modal 설정을 저장하지 못했습니다.");
    } finally {
      setPending("");
    }
  }

  async function toggleModalEnabled(checked: boolean) {
    if (enabledToggleSaving) return;
    setEnabledToggleSaving(true);
    setError("");
    setMessage("");
    try {
      const data = await modalRequest<ModalConfigResponse>("config", {
        modal_enabled: checked,
      });
      const nextValue = Boolean(data.settings?.enabled);
      setDraft((prev) => (prev ? { ...prev, enabled: nextValue } : prev));
      setSavedSnapshot((prev) => {
        try {
          const parsed = prev ? (JSON.parse(prev) as EditableModalSettings) : toEditable(data.settings);
          return JSON.stringify({ ...parsed, enabled: nextValue });
        } catch {
          return JSON.stringify(toEditable(data.settings));
        }
      });
      setStatus((prev) =>
        prev
          ? { ...prev, settings: { ...prev.settings, enabled: nextValue } }
          : prev,
      );
      const msg = nextValue ? "Modal 사용을 켰습니다." : "Modal 사용을 껐습니다.";
      setMessage(msg);
      notify(msg);
      await refreshStatus(true);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Modal 사용 설정을 저장하지 못했습니다.",
      );
    } finally {
      setEnabledToggleSaving(false);
    }
  }

  async function toggleLoraEnabled(checked: boolean) {
    if (loraToggleSaving) return;
    setLoraToggleSaving(true);
    setError("");
    setMessage("");
    try {
      const data = await modalRequest<ModalConfigResponse>("config", {
        modal_lora_enabled: checked,
      });
      const nextValue = Boolean(data.settings?.lora_enabled);
      setDraft((prev) => (prev ? { ...prev, lora_enabled: nextValue } : prev));
      setSavedSnapshot((prev) => {
        try {
          const parsed = prev ? (JSON.parse(prev) as EditableModalSettings) : toEditable(data.settings);
          return JSON.stringify({ ...parsed, lora_enabled: nextValue });
        } catch {
          return JSON.stringify(toEditable(data.settings));
        }
      });
      setStatus((prev) =>
        prev
          ? { ...prev, settings: { ...prev.settings, lora_enabled: nextValue } }
          : prev,
      );
      const msg = nextValue
        ? "Modal LoRA 학습 허용을 켰습니다."
        : "Modal LoRA 학습 허용을 껐습니다.";
      setMessage(msg);
      notify(msg);
    } catch (cause) {
      setError(
        cause instanceof Error ? cause.message : "Modal LoRA 학습 허용 설정을 저장하지 못했습니다.",
      );
    } finally {
      setLoraToggleSaving(false);
    }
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
      workflowsInitialLoadStarted.current = false;
      setWorkflows([]);
      setWorkflowsCheckedAt("");
      setSelectedWorkflows(new Set());
      setLoraCatalog(null);
      setLoraRemoteLoaded(false);
      setSelectedLoras(new Set());
      setLogs([]);
      setLogErrors([]);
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
      await refreshStatus(true);
      notify("이번 달 비용과 볼륨 저장 용량을 조회했습니다.");
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : "비용 정보를 조회하지 못했습니다.");
    } finally {
      setBillingBusy(false);
    }
  }

  async function queryModelInventory() {
    if (inventoryBusy) return;
    setInventoryBusy(true);
    setInventoryError("");
    try {
      const data = await modalRequest<ModalModelInventoryResponse>("models");
      setInventory(data);
      notify("원격 모델 인벤토리를 조회했습니다.");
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
    try {
      const data = await modalRequest<{ ok: boolean; operation: ModalLoraOperation }>(
        "loras/operation",
        { action, item_keys: itemKeys },
      );
      setLoraOperation(data.operation);
      setLoraDeleteConfirm(false);
      notify(
        action === "delete"
          ? "선택한 원격 LoRA 삭제를 시작했습니다."
          : action === "sync"
            ? "선택한 LoRA 동기화를 시작했습니다."
            : "선택한 LoRA 업로드를 시작했습니다.",
      );
    } catch (cause) {
      setLoraError(cause instanceof Error ? cause.message : "LoRA 작업을 시작하지 못했습니다.");
    } finally {
      setLoraBusy(false);
    }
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
    return "상태 확인 필요";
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
                    {status?.connected ? "계정 연결됨" : "미연결"}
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
                  <div className="modal-inline-row">
                    <label className="field">
                      Modal 계정 프로필
                      <input
                        value={draft.profile}
                        spellCheck={false}
                        autoComplete="off"
                        onChange={(event) => updateDraft({ profile: event.target.value })}
                      />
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
                      onClick={() => void refreshStatus(true)}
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
                      <input
                        value={draft.environment}
                        spellCheck={false}
                        autoComplete="off"
                        onChange={(event) => updateDraft({ environment: event.target.value })}
                      />
                    </label>
                    <label className="field">
                      App 이름
                      <input
                        value={draft.deployment_name}
                        spellCheck={false}
                        autoComplete="off"
                        onChange={(event) => updateDraft({ deployment_name: event.target.value })}
                      />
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
                      <strong>{status?.connected ? `연결됨 (${status.settings.profile})` : "미연결"}</strong>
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
                      <strong>
                        {webState?.state === "running"
                          ? "실행 중"
                          : webState?.state === "starting"
                            ? "시작 중"
                            : "꺼짐"}
                      </strong>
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
                      <strong>{billing?.available ? formatUsd(billingSummary?.metered_cost) : "—"}</strong>
                    </div>
                    <div className="modal-metric-card">
                      <small>크레딧·할인 조정액</small>
                      <strong>{billing?.available ? formatUsd(billingSummary?.adjustment_total) : "—"}</strong>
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
                  <span className="muted" role="status">
                    {draftValidation ? "입력 확인 필요" : draftDirty ? "변경됨" : "저장됨"}
                  </span>
                }
              >
                <div className="panel-body form-stack">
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
                        onChange={(web_fast) => updateDraft({ web_fast })}
                      />
                    </div>
                  </div>
                  {draftValidation && (
                    <p className="field-error" role="alert">
                      {draftValidation}
                    </p>
                  )}
                  <div className="comfy-runtime-actions">
                    <button
                      type="button"
                      className="button primary"
                      disabled={!!pending || !!draftValidation}
                      onClick={() => void saveSettings()}
                    >
                      <Save size={15} />
                      {pending === "save" ? "저장 중…" : "설정 저장·적용"}
                    </button>
                    <button
                      type="button"
                      className="button secondary"
                      disabled={!!pending}
                      onClick={() => void refreshStatus(true)}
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
                      {logErrors.map((err, idx) => (
                        <p key={`err-${idx}-${err}`} className="install-console-error">
                          {err}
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
                      ) : (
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
                    <span>{formatElapsed(deployment.elapsed_seconds)}</span>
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
                  <progress
                    className="install-progress"
                    role="progressbar"
                    aria-label="Modal 배포 진행"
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
                  disabled={inventoryBusy || !status?.settings.enabled || !status?.connected}
                  onClick={() => void queryModelInventory()}
                >
                  <RefreshCw size={15} />
                  {inventoryBusy ? "조회 중…" : "원격 모델 조회"}
                </button>
                <button
                  type="button"
                  className="button danger"
                  disabled={inventoryBusy || !inventory?.orphans.length}
                  onClick={() => void previewOrphanCleanup()}
                >
                  <Trash2 size={15} />
                  미관리(Orphan) 모델 정리
                </button>
              </div>
              {inventoryError && <p className="field-error">{inventoryError}</p>}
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
                          <Badge tone={workflowSyncBadgeTone(item.sync_state)}>
                            {modalSyncStateLabels[item.sync_state] || item.sync_state}
                          </Badge>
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
              {installState && installState.state !== "idle" && (
                <div className="modal-progress-box">
                  <div className="modal-progress-head">
                    <strong>{installState.message || "동기화 진행"}</strong>
                    <span>{formatElapsed(installState.elapsed_seconds)}</span>
                  </div>
                  <progress
                    className="install-progress"
                    role="progressbar"
                    aria-label="Modal 동기화 진행"
                    max={Math.max(1, installState.progress?.total_bytes || 1)}
                    value={
                      installState.progress?.mode === "determinate"
                        ? installState.progress.completed_bytes || 0
                        : undefined
                    }
                  />
                  {installState.logs && installState.logs.length > 0 && (
                    <div className="install-console">
                      <div className="install-console-output" role="log" aria-label="동기화 로그" tabIndex={0}>
                        {installState.logs.map((line, idx) => (
                          <p key={`${line.time ?? 0}-${idx}`}>{line.message}</p>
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
                  onClick={() => setLoraDeleteConfirm(true)}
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
                        <Badge tone={loraStateBadgeTone(item.sync_state)}>
                          {modalLoraStateLabels[item.sync_state] || item.sync_state}
                        </Badge>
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
                    <span>{formatElapsed(loraOperation.elapsed_seconds)}</span>
                  </div>
                  <progress
                    className="install-progress"
                    role="progressbar"
                    aria-label="Modal LoRA 작업 진행"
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
            if (!loraBusy) setLoraDeleteConfirm(false);
          }}
          closeDisabled={loraBusy}
          backgroundable={false}
        >
          <div className="form-stack">
            <p>
              선택한 <strong>{selectedLoras.size}개</strong> 항목을 Modal Volume에서 삭제할까요?
            </p>
            <p className="field-help">로컬 PC의 LoRA 파일은 삭제되지 않습니다.</p>
            <div className="modal-actions">
              <button
                type="button"
                className="button secondary"
                disabled={loraBusy}
                onClick={() => setLoraDeleteConfirm(false)}
              >
                취소
              </button>
              <button
                type="button"
                className="button danger"
                disabled={loraBusy}
                onClick={() => void startLoraAction("delete")}
              >
                <Trash2 size={15} />
                원격 삭제
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
