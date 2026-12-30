import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { illustrationRequest } from "./illustration";

export type ExternalConnectionTab = "tunnel" | "tailscale";
export type ConnectionKind = "tunnel" | "tailscale" | "workshop_tailscale";
export type AutoStartKind = "tailscale" | "workshop_tailscale";
export type TunnelReachability = {
  state: "pending" | "reachable" | "unreachable" | "unverified";
  waited_seconds: number;
  last_checked_at: number | null;
  was_reachable: boolean;
};
export type ConnectionState = {
  status: "running" | "stopped" | "error" | "unavailable";
  url?: string | null;
  error?: string;
  enable_url?: string;
  auto_starting?: boolean;
  reachability?: TunnelReachability;
};
type Connections = {
  tunnel: ConnectionState;
  tailscale: ConnectionState;
  workshop_tailscale?: ConnectionState;
  gateway: { status: string; port: number; error?: string };
  workshop?: { port: number };
  tailscale_auto_start?: boolean;
  workshop_tailscale_auto_start?: boolean;
};
type ConnectionAction = "start" | "stop" | "restart";

const reachabilityStatus: Record<TunnelReachability["state"], { text: string; tone: string }> = {
  pending: { text: "등록 대기 중", tone: "pending" },
  reachable: { text: "연결됨", tone: "connected" },
  unreachable: { text: "접속 안 됨", tone: "error" },
  unverified: { text: "접속 미확인", tone: "disconnected" },
};

const connectionPathSegment: Record<ConnectionKind, string> = {
  tunnel: "tunnel",
  tailscale: "tailscale",
  workshop_tailscale: "workshop-tailscale",
};

const autoStartField: Record<AutoStartKind, "tailscale_auto_start" | "workshop_tailscale_auto_start"> = {
  tailscale: "tailscale_auto_start",
  workshop_tailscale: "workshop_tailscale_auto_start",
};

let workshopTailscaleUrlCache: string | null = null;
let workshopTailscaleLoadStarted = false;
const workshopTailscaleListeners = new Set<() => void>();

function normalizeHttpsUrl(value: unknown): string | null {
  return typeof value === "string" && value.startsWith("https://") ? value : null;
}

export function setWorkshopTailscaleUrl(url: string | null) {
  const normalized = normalizeHttpsUrl(url);
  if (workshopTailscaleUrlCache === normalized) return;
  workshopTailscaleUrlCache = normalized;
  workshopTailscaleListeners.forEach(listener => listener());
}

function subscribeWorkshopTailscaleUrl(listener: () => void) {
  workshopTailscaleListeners.add(listener);
  if (!workshopTailscaleLoadStarted) {
    workshopTailscaleLoadStarted = true;
    void fetch("/api/setting/status", { cache: "no-store" })
      .then(response => (response.ok ? response.json() : null))
      .then(payload => {
        if (payload && typeof payload === "object" && "workshop_tailscale_url" in payload) {
          setWorkshopTailscaleUrl(normalizeHttpsUrl((payload as { workshop_tailscale_url?: unknown }).workshop_tailscale_url));
        }
      })
      .catch(() => {});
  }
  return () => { workshopTailscaleListeners.delete(listener); };
}

export function useWorkshopTailscaleUrl() {
  return useSyncExternalStore(
    subscribeWorkshopTailscaleUrl,
    () => workshopTailscaleUrlCache,
    () => null,
  );
}

function extractEnableUrl(error: unknown): string | undefined {
  const value = (error as { data?: { enable_url?: unknown } } | null)?.data?.enable_url;
  return typeof value === "string" && value.startsWith("https://") ? value : undefined;
}

function syncWorkshopTailscaleState(state: ConnectionState | undefined) {
  if (!state) return;
  if (state.status === "running" && state.url) setWorkshopTailscaleUrl(state.url);
  else if (state.status !== "error") setWorkshopTailscaleUrl(null);
}

export function useExternalConnections(active: boolean, focused = true) {
  const [data, setData] = useState<Connections | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState<{ kind: ConnectionKind; action: ConnectionAction } | null>(null);
  const [savingAutoStart, setSavingAutoStart] = useState<AutoStartKind | null>(null);
  const [feedback, setFeedback] = useState<{ kind: ConnectionKind; message: string; error: boolean; enableUrl?: string } | null>(null);
  const busyRef = useRef(false);
  const revision = useRef(0);
  const reload = useCallback(async (signal?: AbortSignal, checkTunnel = false) => {
    const current = ++revision.current;
    try {
      const value = await illustrationRequest(`external-connection/status${checkTunnel ? "?check=1" : ""}`, undefined, signal ?? AbortSignal.timeout(180000));
      if (current !== revision.current || signal?.aborted) return;
      const next = value as Connections;
      setData(next); setError("");
      if ("workshop_tailscale" in next) syncWorkshopTailscaleState(next.workshop_tailscale);
    } catch (e) {
      if (current === revision.current && !signal?.aborted) setError((e as Error).message);
    }
  }, []);

  useEffect(() => {
    if (!active) return;
    const controller = new AbortController();
    const intervalMs = focused ? 5000 : 20000;
    let timer = 0;
    const poll = async () => {
      if (!busyRef.current) await reload(controller.signal);
      if (!controller.signal.aborted) timer = window.setTimeout(poll, intervalMs);
    };
    void poll();
    const focus = () => { if (!busyRef.current) void reload(controller.signal); };
    window.addEventListener("focus", focus);
    return () => { controller.abort(); window.clearTimeout(timer); window.removeEventListener("focus", focus); };
  }, [active, focused, reload]);

  async function run(kind: ConnectionKind, action: ConnectionAction) {
    if (busyRef.current) return;
    busyRef.current = true; ++revision.current;
    setBusy({ kind, action }); setFeedback(null);
    try {
      const value = await illustrationRequest(`external-connection/${connectionPathSegment[kind]}/${action}`, {}, AbortSignal.timeout(180000));
      setData(previous => previous ? { ...previous, [kind]: value } : previous);
      if (kind === "workshop_tailscale") syncWorkshopTailscaleState(value as ConnectionState);
      const message = action === "stop"
        ? (kind === "workshop_tailscale" ? "공방 고정 주소 연결이 종료되어 로컬 전용으로 돌아갔습니다." : "연결이 종료되었습니다.")
        : action === "restart" ? "주소가 재발급되었습니다."
        : kind === "workshop_tailscale" ? "공방 고정 주소가 발급되었습니다. 처음 발급한 경우 HTTPS 인증서 준비로 첫 연결 확인에 수십 초가 걸릴 수 있습니다."
        : kind === "tailscale" ? "고정 주소가 발급되었습니다. 처음 발급한 경우 HTTPS 인증서 준비로 첫 연결 확인에 수십 초가 걸릴 수 있습니다."
        : "주소가 발급되었습니다.";
      setFeedback({ kind, error: false, message });
    } catch (e) {
      setFeedback({ kind, error: true, message: (e as Error).message, enableUrl: extractEnableUrl(e) });
    } finally {
      await reload();
      busyRef.current = false; setBusy(null);
    }
  }
  async function setAutoStart(kind: AutoStartKind, enabled: boolean) {
    if (busyRef.current) return;
    busyRef.current = true; ++revision.current;
    setSavingAutoStart(kind); setFeedback(null);
    const field = autoStartField[kind];
    try {
      const value = await illustrationRequest(`external-connection/${connectionPathSegment[kind]}/auto-start`, { [field]: enabled }, AbortSignal.timeout(30000));
      const saved = Boolean(value[field]);
      setData(previous => previous ? { ...previous, [field]: saved } : previous);
      const message = kind === "workshop_tailscale"
        ? (saved ? "공방 고정 주소의 시작 시 자동 발급을 켰습니다. 다음 공방 시작부터 적용됩니다." : "공방 고정 주소의 시작 시 자동 발급을 껐습니다. 직접 발급하기 전에는 로컬 전용으로 유지됩니다.")
        : (saved ? "시작 시 자동 발급을 켰습니다. 다음 공방 시작부터 적용됩니다." : "시작 시 자동 발급을 껐습니다.");
      setFeedback({ kind, error: false, message });
    } catch (e) {
      setFeedback({ kind, error: true, message: (e as Error).message });
    } finally {
      busyRef.current = false; setSavingAutoStart(null);
    }
  }
  return { data, error, busy, savingAutoStart, feedback, reload, run, setAutoStart };
}

export type ExternalConnections = ReturnType<typeof useExternalConnections>;

export function connectionStatus(connections: ExternalConnections, kind: ConnectionKind) {
  if (connections.busy?.kind === kind) return { text: connections.busy.action === "stop" ? "종료 중" : "연결 중", tone: "pending" };
  if (connections.error || (kind !== "workshop_tailscale" && connections.data?.gateway.status === "error")) return { text: "확인 불가", tone: "error" };
  const state = connections.data?.[kind];
  if (!state) return { text: "확인 중", tone: "pending" };
  if (state.status === "running" && state.url) return reachabilityStatus[state.reachability?.state ?? "reachable"];
  if (state.auto_starting) return { text: "연결 중", tone: "pending" };
  if (state.status === "unavailable") return { text: "미설치", tone: "disconnected" };
  const feedbackEnableUrl = connections.feedback?.kind === kind && connections.feedback.error ? connections.feedback.enableUrl : "";
  if (feedbackEnableUrl || state.enable_url) return { text: "설정 필요", tone: "error" };
  if (state.status === "error" || state.error) return { text: "확인 불가", tone: "error" };
  return { text: "미연결", tone: "disconnected" };
}

export function sidebarConnectionStatus(connections: ExternalConnections, kind: ExternalConnectionTab) {
  const primary = connectionStatus(connections, kind);
  if (kind !== "tailscale" || primary.tone === "connected") return primary;
  const workshop = connectionStatus(connections, "workshop_tailscale");
  if (workshop.tone === "connected") return { text: "공방 연결", tone: "connected" };
  const workshopPending = connections.busy?.kind === "workshop_tailscale" || !!connections.data?.workshop_tailscale?.auto_starting;
  if (primary.tone === "pending" || workshopPending) return { text: "연결 중", tone: "pending" };
  return primary;
}
