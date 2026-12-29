import { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink, Play, RefreshCw, Square, Terminal, TriangleAlert } from "lucide-react";
import { Badge, Panel, Toggle } from "./components";
import { useUnsavedChanges } from "./unsavedChanges";

type VramManagementMode = "dynamic" | "disabled" | "workshop_beta";
type Profile = {
  auto_start: boolean;
  enable_cors: boolean;
  listen_all: boolean;
  fast: boolean;
  disable_dynamic_vram: boolean;
  vram_management_mode: VramManagementMode;
  vram_mode: string;
  cuda_device: number | null;
  extra_args: string;
};
const vramManagementHelp: Record<VramManagementMode, string> = {
  dynamic: "ComfyUI의 DynamicVRAM 방식으로 VRAM과 RAM에 모델을 자동 배치합니다.",
  disabled: "DynamicVRAM을 끄고 기존 ComfyUI 추정 방식으로 모델을 메모리에 불러옵니다.",
  workshop_beta: "VRAM과 RAM 사이를 블록 단위로 양방향 교환해 8GB VRAM 환경에서도 대형 모델과 Strata 연동을 안정적으로 실행합니다.",
};
function resolveVramManagementMode(profile: Partial<Profile>): VramManagementMode {
  if (profile.vram_management_mode === "dynamic" || profile.vram_management_mode === "disabled" || profile.vram_management_mode === "workshop_beta") {
    return profile.vram_management_mode;
  }
  return profile.disable_dynamic_vram ? "disabled" : "dynamic";
}
type Configuration = { port: number; profile: Profile; revision: string };
type Instance = {
  instance_id: number;
  state: string;
  running: boolean;
  pid: number | null;
  port: number | null;
  profile?: Profile;
  exit_code: number | null;
  logs: { seq: number; text: string }[];
  log_seq: number;
  configuration: Configuration;
  startup_error: string;
  port_in_use: boolean;
};
type RuntimeStatus = { installed: boolean; instances: Instance[] };
type Editable = { port: string; cuda_device: string; profile: Profile; revision: string };
const instanceIds = [1, 2, 3];
type RuntimeTab = number;
const runtimeTabs: readonly RuntimeTab[] = [1, 2, 3];
const endpoint = "/api/setting/comfy-runtime";
// A page remount must wait for saves started by the previous page instance.
let runtimeOptionsWrite: Promise<void> = Promise.resolve();

async function runtimeRequest<T>(path = "", body?: unknown, revision?: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${endpoint}${path}`, {
    method: body === undefined ? "GET" : "POST",
    headers: {
      "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2",
      ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      ...(revision ? { "If-Match": revision } : {}),
    },
    body: body === undefined ? undefined : JSON.stringify(body), cache: "no-store", signal,
  });
  const payload = await response.json().catch(() => null);
  if (!response.ok || !payload) throw new Error(payload?.error || `Comfy 실행 요청을 처리하지 못했습니다. (${response.status})`);
  return payload;
}

function editable(configuration: Configuration): Editable {
  const mode = resolveVramManagementMode(configuration.profile);
  return {
    port: String(configuration.port),
    cuda_device: configuration.profile.cuda_device === null ? "" : String(configuration.profile.cuda_device),
    profile: { ...configuration.profile, vram_management_mode: mode, disable_dynamic_vram: mode !== "dynamic" },
    revision: configuration.revision,
  };
}

function validate(draft: Editable): string {
  if (!/^\d+$/.test(draft.port) || Number(draft.port) < 1 || Number(draft.port) > 65535) return "포트는 1~65535 사이의 정수로 입력하세요.";
  if (draft.cuda_device !== "" && (!/^\d+$/.test(draft.cuda_device) || !Number.isSafeInteger(Number(draft.cuda_device)))) return "GPU 번호는 비워두거나 0 이상의 정수로 입력하세요.";
  return "";
}

function useRuntimeOptions(onReview: (id: number) => void) {
  const latest = useRef<{ drafts: Record<number, Editable>; saved: Record<number, Editable>; errors: Record<number, string> }>({ drafts: {}, saved: {}, errors: {} });
  const [options, setOptions] = useState(latest.current);
  const [saving, setSaving] = useState<number | null>(null);
  const writing = useRef<Promise<void> | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  const mounted = useRef(false);
  const publish = useCallback(() => { if (mounted.current) setOptions({ ...latest.current }); }, []);

  const flush = useCallback((): Promise<void> => {
    clearTimeout(timer.current);
    if (writing.current) return writing.current;
    writing.current = runtimeOptionsWrite.then(async () => {
      // Serialize saves across tabs and preserve edits made while a save is in flight.
      while (true) {
        const id = instanceIds.find((id) => {
          const { drafts, saved, errors } = latest.current;
          return drafts[id] && !errors[id] && !validate(drafts[id]) && JSON.stringify(drafts[id]) !== JSON.stringify(saved[id]);
        });
        if (id === undefined) break;
        const snapshot = latest.current.drafts[id];
        if (mounted.current) setSaving(id);
        try {
          const configuration = await runtimeRequest<Configuration>(`/${id}/config`, {
            port: Number(snapshot.port), profile: { ...snapshot.profile, cuda_device: snapshot.cuda_device === "" ? null : Number(snapshot.cuda_device) },
          }, snapshot.revision);
          const stored = editable(configuration);
          const current = latest.current.drafts[id];
          latest.current = {
            ...latest.current,
            drafts: { ...latest.current.drafts, [id]: current === snapshot ? stored : { ...current, revision: stored.revision } },
            saved: { ...latest.current.saved, [id]: stored },
          };
        } catch (cause) {
          latest.current = { ...latest.current, errors: { ...latest.current.errors, [id]: cause instanceof Error ? cause.message : "실행 옵션을 저장하지 못했습니다." } };
        }
        publish();
      }
    }).finally(() => {
      writing.current = null;
      if (mounted.current) setSaving(null);
    });
    runtimeOptionsWrite = writing.current;
    return writing.current;
  }, [publish]);

  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      // Finish valid pending edits when navigating to another settings page.
      void flush();
    };
  }, [flush]);
  useUnsavedChanges(instanceIds.map(id => ({ label: `Comfy#${id} · 실행 옵션`,
    dirty: JSON.stringify(options.drafts[id]) !== JSON.stringify(options.saved[id]), busy: saving === id,
    error: options.errors[id], validation: options.drafts[id] ? validate(options.drafts[id]) : "",
    page: "comfy-runtime", pageTitle: "Comfy 실행 관리", onReview: () => onReview(id) })));

  useEffect(() => {
    timer.current = setTimeout(() => void flush(), 400);
    return () => clearTimeout(timer.current);
  }, [options, flush]);

  function load(instances: Instance[], reloadId?: number) {
    const { drafts, saved, errors } = latest.current;
    const next = { drafts: { ...drafts }, saved: { ...saved }, errors: { ...errors } };
    let changed = false;
    for (const instance of instances) {
      const id = instance.instance_id;
      if (!drafts[id] || id === reloadId) {
        next.drafts[id] = next.saved[id] = editable(instance.configuration);
        next.errors[id] = "";
        changed = true;
      }
    }
    if (changed) { latest.current = next; publish(); }
  }

  function edit(id: number, patch: Partial<Editable>) {
    latest.current = { ...latest.current, drafts: { ...latest.current.drafts, [id]: { ...latest.current.drafts[id], ...patch } }, errors: { ...latest.current.errors, [id]: "" } };
    publish();
  }

  async function save(id: number) {
    await flush();
    if (latest.current.errors[id]) throw new Error(latest.current.errors[id]);
    const draft = latest.current.drafts[id];
    if (validate(draft)) throw new Error(validate(draft));
    return draft.revision;
  }

  function retry(id: number) {
    latest.current = { ...latest.current, errors: { ...latest.current.errors, [id]: "" } };
    publish();
    void flush();
  }

  return { ...options, saving, load, edit, save, retry };
}

export function ComfyRuntimePage() {
  const [selected, setSelected] = useState<RuntimeTab>(1);
  const selectedInstanceId = selected;
  const [status, setStatus] = useState<RuntimeStatus | null>(null);
  const options = useRuntimeOptions(setSelected);
  const { drafts, saved, saving, errors: saveErrors } = options;
  const [connectionError, setConnectionError] = useState("");
  const [errors, setErrors] = useState<Record<number, string>>({});
  const [messages, setMessages] = useState<Record<number, string>>({});
  const [pending, setPending] = useState<{ id: number; action: string } | null>(null);
  const [consoleOpen, setConsoleOpen] = useState(true);
  const consoleOutput = useRef<HTMLDivElement>(null);
  const followOutput = useRef(true);
  const requestSequence = useRef(0);
  const busy = useRef(false);
  const mounted = useRef(false);

  async function refresh(signal?: AbortSignal, reloadId?: number) {
    const sequence = ++requestSequence.current;
    await runtimeOptionsWrite;
    const next = await runtimeRequest<RuntimeStatus>("", undefined, undefined, signal);
    if (!mounted.current || sequence !== requestSequence.current) return;
    setStatus(next);
    setConnectionError("");
    options.load(next.instances, reloadId);
  }

  useEffect(() => {
    mounted.current = true;
    const controller = new AbortController();
    let timer: number;
    const poll = async () => {
      try { if (!busy.current) await refresh(controller.signal); }
      catch (cause) {
        if (!controller.signal.aborted) setConnectionError(cause instanceof Error ? cause.message : "실행 상태를 불러올 수 없습니다.");
      } finally { if (!controller.signal.aborted) timer = window.setTimeout(poll, 1500); }
    };
    void poll();
    return () => { mounted.current = false; controller.abort(); window.clearTimeout(timer); };
  }, []);

  const instance = status?.instances.find((item) => item.instance_id === selectedInstanceId);
  const draft = drafts[selectedInstanceId];
  const dirty = !!draft && JSON.stringify(draft) !== JSON.stringify(saved[selectedInstanceId]);
  const portValid = !!draft && /^\d+$/.test(draft.port) && Number(draft.port) >= 1 && Number(draft.port) <= 65535;
  const validation = draft ? validate(draft) : "";
  const saveLabel = saveErrors[selectedInstanceId] ? "자동 저장 실패" : saving === selectedInstanceId ? "저장 중…" : dirty ? validation ? "입력 확인 필요" : "저장 대기 중…" : "자동 저장됨";
  const activePort = instance?.running ? instance.port : Number(draft?.port);
  const activeHost = (instance?.running ? instance.profile?.listen_all : draft?.profile.listen_all) ? "0.0.0.0" : "127.0.0.1";
  const draftExposedOptions = [
    ...(draft?.profile.listen_all ? ["외부 접속 허용 (0.0.0.0)"] : []),
    ...(draft?.profile.enable_cors ? ["CORS 전체 허용 (*)"] : []),
  ];
  const runningExposedOptions = instance?.running ? [
    ...(instance.profile?.listen_all ? ["외부 접속 허용 (0.0.0.0)"] : []),
    ...(instance.profile?.enable_cors ? ["CORS 전체 허용 (*)"] : []),
  ] : [];
  const portInUse = instance?.port_in_use && Number(draft?.port) === instance.configuration.port;
  const stateLabel = connectionError ? "상태 확인 실패" : !instance ? "상태 확인 중…" : instance.running ? "실행 중" : portInUse ? "포트 사용 중" : instance.state === "exited" && instance.exit_code !== 0 ? "실행 오류" : "중지됨";

  function edit(patch: Partial<Editable>) {
    options.edit(selectedInstanceId, patch);
    setMessages((current) => ({ ...current, [selectedInstanceId]: "" }));
    setErrors((current) => ({ ...current, [selectedInstanceId]: "" }));
  }
  function toggle(key: "auto_start" | "enable_cors" | "listen_all" | "fast", label: string, help: string) {
    return <div className="setting-row"><div><strong>{label}</strong><p>{help}</p></div><Toggle label={label} checked={draft.profile[key]} onChange={(value) => edit({ profile: { ...draft.profile, [key]: value } })} /></div>;
  }
  async function act(action: "start" | "stop" | "free-memory" | "reload") {
    if (!draft || busy.current) return;
    const id = selectedInstanceId;
    busy.current = true;
    ++requestSequence.current;
    setPending({ id, action });
    setErrors((current) => ({ ...current, [id]: "" }));
    setMessages((current) => ({ ...current, [id]: "" }));
    try {
      if (action === "reload") await refresh(undefined, id);
      else {
        const revision = action === "start" ? await options.save(id) : draft.revision;
        const result = await runtimeRequest<{ message?: string }>(`/${id}/${action}`, {}, revision);
        if (mounted.current) setMessages((current) => ({ ...current, [id]: {
          start: "Comfy 실행을 요청했습니다. 준비 상태는 실행 로그에서 확인하세요.", stop: "Comfy를 종료했습니다.", "free-memory": result.message || "VRAM/RAM 정리를 요청했습니다. 실행 중인 작업이 있으면 완료 후 적용됩니다.",
        }[action] }));
        await refresh();
      }
    } catch (cause) {
      if (mounted.current) setErrors((current) => ({ ...current, [id]: cause instanceof Error ? cause.message : "Comfy 요청을 처리하지 못했습니다." }));
    } finally {
      busy.current = false;
      if (mounted.current) setPending(null);
    }
  }

  useLayoutEffect(() => {
    if (followOutput.current && consoleOutput.current) consoleOutput.current.scrollTop = consoleOutput.current.scrollHeight;
  }, [selected, instance?.log_seq, consoleOpen]);

  return <div className="stack comfy-runtime-page">
    <div className="llm-tabs comfy-instance-tabs" role="tablist" aria-label="Comfy 실행 인스턴스">
      {runtimeTabs.map((tab, index) => <button key={tab} type="button" role="tab" id={`comfy-tab-${tab}`} aria-controls={`comfy-panel-${tab}`} aria-selected={selected === tab} tabIndex={selected === tab ? 0 : -1}
        onClick={() => { setSelected(tab); followOutput.current = true; }} onKeyDown={(event) => {
          if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
          event.preventDefault();
          const next = event.key === "Home" ? runtimeTabs[0] : event.key === "End" ? runtimeTabs[runtimeTabs.length - 1] : runtimeTabs[(index + (event.key === "ArrowRight" ? 1 : runtimeTabs.length - 1)) % runtimeTabs.length];
          setSelected(next); followOutput.current = true; document.getElementById(`comfy-tab-${next}`)?.focus();
        }}><span className={`comfy-state-dot ${!connectionError && status?.instances.find((item) => item.instance_id === tab)?.running ? "running" : ""}`} />Comfy#{tab}</button>)}
    </div>
    {connectionError && <p className="field-error" role="alert">{connectionError}</p>}
    {!draft || !instance ? <p role="status">실행 설정을 불러오는 중…</p> : <div id={`comfy-panel-${selectedInstanceId}`} role="tabpanel" aria-labelledby={`comfy-tab-${selectedInstanceId}`} className="stack">
      <Panel title="실행 옵션" aside={<span className={saveErrors[selectedInstanceId] ? "field-error" : "muted"} role="status">{saveLabel}</span>}>
        <div className="panel-body form-stack">
          <p className="field-help">변경한 옵션은 자동 저장되며, 다음 실행부터 적용됩니다.</p>
          <fieldset className="comfy-runtime-fields" disabled={!!pending}>
            <div className="comfy-runtime-grid">
              <label className="field">포트<input type="number" min={1} max={65535} step={1} value={draft.port} onChange={(event) => edit({ port: event.target.value })} /></label>
              <label className="field">VRAM 모드<select value={draft.profile.vram_mode} onChange={(event) => edit({ profile: { ...draft.profile, vram_mode: event.target.value } })}>
                <option value="auto">자동</option><option value="highvram">High VRAM</option><option value="lowvram">Low VRAM</option><option value="novram">No VRAM</option>
              </select></label>
              <label className="field">GPU 번호<input type="number" min={0} step={1} placeholder="자동" value={draft.cuda_device} onChange={(event) => edit({ cuda_device: event.target.value })} /></label>
            </div>
            {toggle("enable_cors", "CORS 전체 허용", "다른 웹 페이지에서 ComfyUI API에 접근할 수 있도록 허용합니다. 일반 로컬 사용에서는 끄세요. 켜 두면 방문한 외부 웹페이지·스크립트가 로컬 ComfyUI에 무단 요청을 보낼 수 있습니다.")}
            {toggle("listen_all", "외부 접속 허용", "0.0.0.0으로 열어 외부 네트워크와 다른 기기의 접속을 허용합니다. 일반 로컬 사용에서는 끄세요. ComfyUI는 자체 인증이 없어 외부에 노출되면 임의 파일 업로드나 채굴기 설치 같은 공격에 악용될 수 있습니다.")}
            {draftExposedOptions.length > 0 && <div className="comfy-runtime-security-warning" role="alert">
              <TriangleAlert size={16} aria-hidden="true" />
              <div>
                <strong>보안 주의 · {draftExposedOptions.join(", ")} 켜짐</strong>
                <p>ComfyUI에는 별도 로그인 인증이 없습니다. 외부 네트워크나 악성 웹페이지에서 접근할 수 있는 상태가 되면 무단 실행이나 채굴기 설치 피해가 발생할 수 있습니다. 일반 로컬 사용에서는 두 옵션을 모두 끄고 사용하세요.</p>
              </div>
            </div>}
            {toggle("fast", "Fast 모드", "ComfyUI의 실험적 최적화를 활성화합니다.")}
            <label className="field">VRAM 관리 방식<select value={draft.profile.vram_management_mode} onChange={(event) => {
              const mode = event.target.value as VramManagementMode;
              edit({ profile: { ...draft.profile, vram_management_mode: mode, disable_dynamic_vram: mode !== "dynamic" } });
            }}>
              <option value="dynamic">DynamicVRAM 활성화</option>
              <option value="disabled">DynamicVRAM 비활성화</option>
              <option value="workshop_beta">Comfy공방 관리(BETA)</option>
            </select><span className="field-help">{vramManagementHelp[draft.profile.vram_management_mode]}</span></label>
            <label className="field">추가 실행 인자<input value={draft.profile.extra_args} placeholder="--fp32-vae --reserve-vram 1" autoComplete="off" spellCheck={false} onChange={(event) => edit({ profile: { ...draft.profile, extra_args: event.target.value } })} /><span className="field-help">공백이 있는 값은 큰따옴표로 감싸세요.</span></label>
          </fieldset>
          {validation && <p className="field-error" role="alert">{validation}</p>}
          {saveErrors[selectedInstanceId] && <p className="field-error" role="alert">{saveErrors[selectedInstanceId]}</p>}
          <div className="comfy-runtime-actions">
            {saveErrors[selectedInstanceId] && <button className="button secondary" disabled={!!pending || saving !== null || !!validation} onClick={() => options.retry(selectedInstanceId)}><RefreshCw size={15} />자동 저장 다시 시도</button>}
            <button className="button secondary" disabled={!!pending || saving !== null || (dirty && !validation && !saveErrors[selectedInstanceId])} onClick={() => void act("reload")}><RefreshCw size={15} />저장된 설정 다시 불러오기</button>
          </div>
        </div>
      </Panel>
      <Panel title={`Comfy#${selectedInstanceId}`} aside={<Badge tone={instance.running && !connectionError ? "green" : "neutral"}>{stateLabel}</Badge>}>
        <div className="panel-body form-stack">
          <div className="comfy-runtime-summary"><span>{activeHost}:{activePort}</span>{instance.pid && <span>PID {instance.pid}</span>}{instance.state === "exited" && instance.exit_code !== null && <span>종료 코드 {instance.exit_code}</span>}</div>
          {runningExposedOptions.length > 0 && draftExposedOptions.length === 0 && <div className="comfy-runtime-security-warning" role="alert">
            <TriangleAlert size={16} aria-hidden="true" />
            <div>
              <strong>재시작 필요 · 현재 실행 중인 Comfy#{selectedInstanceId}에 {runningExposedOptions.join(", ")} 적용 중</strong>
              <p>변경한 로컬 전용 설정을 적용하려면 Comfy를 종료한 뒤 다시 실행하세요.</p>
            </div>
          </div>}
          {instance.running && instance.port !== null && instance.port !== instance.configuration.port && runningExposedOptions.length === 0 && <p className="field-help" role="status">현재 포트 {instance.port}에서 실행 중입니다. 저장된 포트({instance.configuration.port})를 적용하려면 종료한 뒤 다시 실행하세요.</p>}
          <div className="comfy-runtime-actions">
            <fieldset className="comfy-runtime-launch" disabled={!!pending}>
              <div className="comfy-runtime-autostart">
                <span>매니저 시작 시 자동 실행</span>
                <Toggle label="매니저 시작 시 자동 실행" checked={draft.profile.auto_start} onChange={(value) => edit({ profile: { ...draft.profile, auto_start: value } })} />
              </div>
              <button className="button primary" disabled={!!pending || !!connectionError || instance.running || !status?.installed || !!validation || !!saveErrors[selectedInstanceId] || portInUse} onClick={() => void act("start")}><Play size={15} />{pending?.id === selectedInstanceId && pending.action === "start" ? "실행 중…" : "실행"}</button>
            </fieldset>
            <button className="button secondary" disabled={!instance.running && !portValid} onClick={() => window.open(`http://127.0.0.1:${activePort}/`, "_blank", "noopener,noreferrer")}><ExternalLink size={15} />ComfyUI 접속</button>
            <button className="button secondary" disabled={!!pending || !!connectionError || !instance.running} onClick={() => void act("free-memory")}><RefreshCw size={15} />VRAM/RAM 정리</button>
            <button className="button danger" disabled={!!pending || !!connectionError || !instance.running} onClick={() => void act("stop")}><Square size={14} />{pending?.id === selectedInstanceId && pending.action === "stop" ? "종료 중…" : "종료"}</button>
          </div>
          {!status?.installed && <p className="field-error">ComfyUI가 설치되지 않았습니다. 초기 설치를 완료한 뒤 실행하세요.</p>}
          {portInUse && <p className="field-error">포트 {draft.port}를 다른 프로세스가 사용 중입니다. 해당 프로그램을 종료하거나 포트를 변경하세요.</p>}
          {pending?.id === selectedInstanceId && <p role="status">{pending.action === "stop" ? "Comfy 종료 중…" : pending.action === "start" ? "Comfy 실행 준비 중…" : "요청 처리 중…"}</p>}
          {(errors[selectedInstanceId] || instance.startup_error) && <p className="field-error" role="alert">{errors[selectedInstanceId] || instance.startup_error}</p>}
          {messages[selectedInstanceId] && <p className="field-help" role="status">{messages[selectedInstanceId]}</p>}
        </div>
      </Panel>
      <section className="install-console" aria-label={`Comfy#${selectedInstanceId} 실행 로그`}>
        <button className="install-console-toggle" aria-expanded={consoleOpen} aria-controls="comfy-console-output" onClick={() => setConsoleOpen((open) => !open)}><Terminal size={16} /><span className="install-console-name">Comfy#{selectedInstanceId}</span><span className="install-console-mode">실행 로그</span>{consoleOpen ? <ChevronDown size={16} /> : <ChevronRight size={16} />}</button>
        {consoleOpen && <div id="comfy-console-output" className="install-console-output" ref={consoleOutput} role="region" aria-label="ComfyUI 출력" tabIndex={0} onScroll={(event) => { const element = event.currentTarget; followOutput.current = element.scrollHeight - element.scrollTop - element.clientHeight < 48; }}>
          {instance.logs.length ? instance.logs.map((line) => <p key={line.seq}>{line.text.replace(/\u001b\[[0-?]*[ -/]*[@-~]/g, "").replace(/\r?\n$/, "") || "\u00a0"}</p>) : <p className="install-console-empty">Comfy를 실행하면 로그가 표시됩니다.</p>}
        </div>}
      </section>
    </div>}
  </div>;
}
