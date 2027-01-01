import { useCallback, useEffect, useState, type Dispatch, type SetStateAction } from "react";
import { ChevronRight, FlaskConical, KeyRound, Plus, RefreshCw, Trash2 } from "lucide-react";
import { Badge, CredentialField, Empty, Modal, Panel, Toggle } from "./components";
import { type Draft } from "./data";
import {
  decisionImageFormats, imagePdfDefaults, isDecisionService, isDecisionSlot, isRisuSlot,
  LLM_DECISION_DEFAULT_IMAGE_FORMAT, LLM_DECISION_DEFAULT_MODEL, LLM_DECISION_DEFAULT_URL,
  llmSp, llmSpProfile, llmSpReasoningSummary, llmSpWorkflow,
  llmSlotLabel, risuModelModeLabel, services, serviceName, type DecisionImageFormat, type LlmSlot, type LocalReasoningEffort, type LocalVisionDevice,
} from "./llm";
import { httpUrl } from "./urls";
import { LlmTestModal } from "./LlmTestModal";
import { LlmRoutingPanel } from "./LlmRoutingPanel";

interface RisuBridgeStatus {
  connected: boolean;
  clients: number;
  supported_clients: number;
  active_polls: number;
  active_jobs: number;
  pending_jobs: number;
  completed_count: number;
  error_count: number;
  plugin_version: string;
  last_seen_ago_sec: number | null;
  last_model: string;
  last_error: string;
}

const llmTabs = [["providers", "프로바이더 공통 설정"], ["settings", "LLM 설정"], ["routing", "외부 LLM 분기"]];

function NumberField({ label, value, onChange, min = 0, max, step = 1, help, timeout = false }: {
  label: string; value: number; onChange: (value: number) => void;
  min?: number; max?: number; step?: number; help?: string; timeout?: boolean;
}) {
  const [text, setText] = useState(String(value));
  const number = Number(text);
  const valid = text.trim() !== "" && Number.isFinite(number) && number >= min &&
    (max === undefined || number <= max) && (step !== 1 || Number.isInteger(number)) &&
    (!timeout || number === 0 || number >= 10);
  return <label className="field">{label}
    <input type="number" aria-label={label} value={text} min={min} max={max} step={step} aria-invalid={!valid}
      onChange={(e) => { setText(e.target.value); }}
      onBlur={() => { if (valid) onChange(number); }} />
    {help && <span className="field-help">{help}</span>}
    {!valid && <span className="llm-field-error">{timeout ? "0 또는 10~3600초를 입력하세요." : `${min} 이상${max === undefined ? "" : ` ${max} 이하`}의 ${step === 1 ? "정수" : "숫자"}를 입력하세요.`}</span>}
  </label>;
}

function JsonField({ label, value, onChange, headers = false, credential = false, onValidityChange }: {
  label: string; value: string; onChange: (value: string) => void; headers?: boolean; credential?: boolean;
  onValidityChange?: (valid: boolean) => void;
}) {
  const [text, setText] = useState(value);
  function error(raw: string) {
    if (!raw.trim()) return "";
    try {
      const parsed = JSON.parse(raw);
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return "JSON 객체를 입력하세요.";
      if (headers && !Object.values(parsed).every((v) => typeof v === "string")) return "헤더 값은 문자열이어야 합니다.";
      if (credential && (!parsed.project_id || !parsed.client_email || !parsed.private_key)) return "project_id, client_email, private_key가 포함된 서비스 계정 JSON을 입력하세요.";
    } catch { return "JSON 문법을 확인하세요. 수정 중인 내용은 아직 저장되지 않았습니다."; }
    return "";
  }
  const message = error(text);
  return <label className="field">{label}
    <textarea className="llm-json" aria-label={label} value={text} spellCheck={false} autoComplete="off" aria-invalid={!!message}
      placeholder={credential ? "서비스 계정 JSON을 붙여 넣으세요" : "{}"}
      onChange={(e) => { const next = e.target.value; setText(next); const valid = !error(next); onValidityChange?.(valid); if (valid) onChange(next); }} />
    {message && <span className="llm-field-error" role="status">{message}</span>}
  </label>;
}

function ServiceField({ value, onChange }: { value: string; onChange: (service: string) => void }) {
  return <label className="field">LLM 서비스 선택
    <select required value={value} onChange={(e) => onChange(e.target.value)}>
      <option value="" disabled>서비스를 선택하세요</option>
      {services.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
    </select>
  </label>;
}

function validBaseUrl(value: string) {
  return !value || httpUrl(value.replaceAll("{model}", "model"));
}

function hasFixedBaseUrl(service: string) {
  return service === "vertex" || service === "gemini" || service === "claude";
}

function BaseUrlField({ service, value, onChange }: { service: string; value: string; onChange: (url: string) => void }) {
  const fixed = hasFixedBaseUrl(service);
  const decision = isDecisionService(service);
  return <label className="field">베이스 URL (옵션)
    <input aria-label="베이스 URL (옵션)" disabled={fixed} value={fixed ? "" : value} onChange={(e) => onChange(e.target.value)}
      placeholder={fixed ? "서비스 기본 URL 사용" : decision ? `예: ${LLM_DECISION_DEFAULT_URL} 또는 https://openrouter.ai/api/v1 (비워두면 ${LLM_DECISION_DEFAULT_URL}/v1/systemone)` : "비워두면 서비스 기본 URL 사용"}
      aria-invalid={!fixed && !validBaseUrl(value)} />
    {decision && <span className="field-help">호스트 또는 /v1 경로를 입력하면 자동으로 /v1/systemone으로 연결합니다. 로컬 주소(localhost·127.0.0.1)는 API 키 없이 호출할 수 있습니다.</span>}
    {!fixed && !validBaseUrl(value) && <span className="llm-field-error">사용자명·비밀번호가 없는 HTTP(S) 주소를 입력하세요.</span>}
  </label>;
}

function DecisionImageFormatField({ value, onChange }: { value: DecisionImageFormat; onChange: (format: DecisionImageFormat) => void }) {
  return <label className="field">이미지 전송 형식
    <select aria-label="이미지 전송 형식" value={value} onChange={(e) => onChange(e.target.value as DecisionImageFormat)}>
      {decisionImageFormats.map(([id, label]) => <option key={id} value={id}>{label}</option>)}
    </select>
    <span className="field-help">자동 감지는 OpenRouter·Ollama·TypeSafe 주소를 즉시 구분하고, 서드파티 프록시에서 형식 오류가 나면 자동으로 재시도합니다. 프록시가 이미지를 무시하거나 특정 규격만 받는 경우 직접 선택하세요.</span>
  </label>;
}

export function LlmPage({ draft, setDraft, apiKeys, setApiKeys, isSaved, revision }: {
  draft: Draft; setDraft: Dispatch<SetStateAction<Draft>>;
  apiKeys: Record<string, string>; setApiKeys: Dispatch<SetStateAction<Record<string, string>>>;
  isSaved: boolean; revision: string;
}) {
  const [selected, setSelected] = useState("llm1");
  const [tab, setTab] = useState("providers");
  const [testing, setTesting] = useState(false);
  const [selectedProviderId, setSelectedProviderId] = useState(draft.llmProviders[0]?.id ?? "");
  const [adding, setAdding] = useState(false);
  const [name, setName] = useState("");
  const [newService, setNewService] = useState("");
  const [newUrl, setNewUrl] = useState("");
  const [newDecisionImageFormat, setNewDecisionImageFormat] = useState<DecisionImageFormat>(LLM_DECISION_DEFAULT_IMAGE_FORMAT);
  const [newKey, setNewKey] = useState("");
  const [newConcurrency, setNewConcurrency] = useState(1);
  const [keyValid, setKeyValid] = useState(true);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [imagePdfReset, setImagePdfReset] = useState(0);
  const [risuStatus, setRisuStatus] = useState<RisuBridgeStatus | null>(null);
  const [risuStatusLoading, setRisuStatusLoading] = useState(false);
  const [localWorkflowInstallState, setLocalWorkflowInstallState] = useState<Record<string, { installed: boolean }>>({});
  const slot = draft.llms.find((entry) => entry.id === selected) ?? draft.llms[0];
  const spProfile = llmSpProfile(slot.id);
  const spWorkflow = spProfile ? llmSpWorkflow(slot.local_workflow) : null;
  const spUsesEffort = spWorkflow?.reasoning_control === "effort";
  const spSupportsVisionDevice = Boolean(spWorkflow?.supports_vision_device);
  const spThinkingMode: "off" | "on" = slot.local_thinking_mode === "on" ? "on" : "off";
  const spReasoningEffort: LocalReasoningEffort =
    slot.local_reasoning_effort === "low" || slot.local_reasoning_effort === "high" || slot.local_reasoning_effort === "xhigh"
      ? slot.local_reasoning_effort
      : "off";
  const spVisionDevice: LocalVisionDevice =
    slot.local_vision_device === "gpu" || slot.local_vision_device === "cpu"
      ? slot.local_vision_device
      : "auto";
  const risuSlot = isRisuSlot(slot.id);
  const decisionSlot = isDecisionSlot(slot.id);
  const decisionProviders = draft.llmProviders.filter((entry) => isDecisionService(entry.service));
  const chatProviders = draft.llmProviders.filter((entry) => !isDecisionService(entry.service));
  const provider = draft.llmProviders.find((entry) => entry.id === slot.providerId);
  const selectedProvider = draft.llmProviders.find((entry) => entry.id === selectedProviderId) ?? draft.llmProviders[0];
  const gemini = provider?.service === "gemini" || provider?.service === "vertex";
  const deletingProvider = draft.llmProviders.find((entry) => entry.id === deletingId);
  const affectedSlots = draft.llms.filter((entry) => entry.providerId === deletingId);
  const loadRisuStatus = useCallback(async () => {
    setRisuStatusLoading(true);
    try {
      const response = await fetch("/api/setting/llm/risu-bridge/status", {
        cache: "no-store",
        headers: { "X-Comfy-Settings": "1" },
      });
      if (response.ok) {
        const data = await response.json();
        if (data && typeof data === "object") setRisuStatus(data as RisuBridgeStatus);
      }
    } catch {
      // Keep the last known bridge snapshot on transient poll errors.
    } finally {
      setRisuStatusLoading(false);
    }
  }, []);
  useEffect(() => {
    if (tab !== "settings" || !spProfile) return;
    let disposed = false;
    fetch("/api/setting/workflows", {
      cache: "no-store",
      headers: { "X-Comfy-Settings": "1", "X-Comfy-Settings-Schema": "2" },
    })
      .then((response) => (response.ok ? response.json() : null))
      .then((data) => {
        if (disposed || !data || !Array.isArray(data.items)) return;
        const map: Record<string, { installed: boolean }> = {};
        for (const item of data.items) {
          if (item && typeof item.id === "string") {
            map[item.id] = { installed: Boolean(item.workflowInstalled && item.modelsInstalled) };
          }
        }
        setLocalWorkflowInstallState(map);
      })
      .catch(() => {
        // Keep last known workflow installation status on transient fetch errors.
      });
    return () => { disposed = true; };
  }, [tab, spProfile]);
  useEffect(() => {
    if (tab !== "settings" || !risuSlot) return;
    void loadRisuStatus();
    const timer = window.setInterval(() => {
      if (document.visibilityState === "visible") void loadRisuStatus();
    }, 5000);
    return () => window.clearInterval(timer);
  }, [tab, risuSlot, loadRisuStatus]);
  function edit(patch: Partial<LlmSlot>) {
    setDraft((current) => ({ ...current, llms: current.llms.map((entry) => entry.id === slot.id ? { ...entry, ...patch } : entry) }));
  }
  function resetImagePdf() {
    edit({ ...imagePdfDefaults });
    setImagePdfReset((value) => value + 1);
  }
  function toggle(field: "stream" | "vision_compress" | "gemini_base64" | "pdf_prompt", label: string, help: string) {
    return <div className="setting-row"><div><strong>{label}</strong><p>{help}</p></div>
      <Toggle label={label} checked={slot[field]} onChange={(value) => edit({ [field]: value })} /></div>;
  }
  return <div className="stack llm-page">
    <div className="llm-tabs" role="tablist" aria-label="LLM API 관리">
      {llmTabs.map(([id, label], index) =>
        <button key={id} type="button" role="tab" id={`llm-tab-${id}`} aria-controls={`llm-panel-${id}`} aria-selected={tab === id}
          tabIndex={tab === id ? 0 : -1} onClick={() => setTab(id)} onKeyDown={(e) => {
            if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
            e.preventDefault();
            const nextIndex = e.key === "Home" ? 0 : e.key === "End" ? llmTabs.length - 1 :
              (index + (e.key === "ArrowRight" ? 1 : -1) + llmTabs.length) % llmTabs.length;
            const next = llmTabs[nextIndex][0];
            setTab(next); document.getElementById(`llm-tab-${next}`)?.focus();
          }}>{label}</button>)}
    </div>
    <div className="llm-tab-panel" id="llm-panel-providers" role="tabpanel" aria-labelledby="llm-tab-providers" hidden={tab !== "providers"}>
      <div className="content-grid api-layout llm-provider-layout">
        <Panel title="프로바이더" aside={<button type="button" className="button" onClick={() => { setName(""); setNewService(""); setNewUrl(""); setNewDecisionImageFormat(LLM_DECISION_DEFAULT_IMAGE_FORMAT); setNewKey(""); setNewConcurrency(1); setKeyValid(true); setAdding(true); }}><Plus size={15} />프로바이더 추가</button>}>
          <div className="provider-list" aria-label="프로바이더 선택">
            {draft.llmProviders.map((entry, index) => <button type="button" key={entry.id}
              className={`provider-option ${entry.id === selectedProvider?.id ? "selected" : ""}`}
              aria-pressed={entry.id === selectedProvider?.id} onClick={() => setSelectedProviderId(entry.id)}>
              <span className={`provider-logo provider-${index % 3}`}><KeyRound size={23} /></span>
              <div className="llm-provider-label"><strong>{entry.name}</strong><small>{serviceName(entry.service)}</small></div>
              <Badge tone={apiKeys[entry.id] ? "green" : "neutral"}>{apiKeys[entry.id] ? "키 입력됨" : "키 미입력"}</Badge>
              <ChevronRight size={15} />
            </button>)}
          </div>
          {!draft.llmProviders.length && <Empty title="등록된 프로바이더가 없습니다">프로바이더 추가에서 사용할 LLM 서비스를 등록하세요.</Empty>}
        </Panel>
        {selectedProvider && <Panel title={selectedProvider.name} aside={<button type="button" className="button danger" aria-label={`${selectedProvider.name} 삭제`} onClick={() => setDeletingId(selectedProvider.id)}><Trash2 size={14} />삭제</button>}>
          <div className="panel-body form-stack" key={selectedProvider.id}>
            <ServiceField value={selectedProvider.service} onChange={(service) => setDraft((current) => {
              const nextIsDecision = isDecisionService(service);
              const prevIsDecision = isDecisionService(selectedProvider.service);
              return {
                ...current,
                llmProviders: current.llmProviders.map((entry) => {
                  if (entry.id !== selectedProvider.id) return entry;
                  const { decisionImageFormat, ...rest } = entry;
                  return {
                    ...rest,
                    service,
                    url: hasFixedBaseUrl(service) ? "" : entry.url,
                    name: entry.name === serviceName(entry.service) ? serviceName(service) : entry.name,
                    ...(nextIsDecision ? { decisionImageFormat: decisionImageFormat ?? LLM_DECISION_DEFAULT_IMAGE_FORMAT } : {}),
                  };
                }),
                llms: nextIsDecision === prevIsDecision
                  ? current.llms
                  : current.llms.map((entry) =>
                    entry.providerId === selectedProvider.id && isDecisionSlot(entry.id) !== nextIsDecision
                      ? { ...entry, providerId: "" }
                      : entry,
                  ),
              };
            })} />
            <label className="field">프로바이더 이름<input value={selectedProvider.name} maxLength={128} onChange={(e) => {
              const value = e.target.value;
              if (value.trim()) setDraft((current) => ({ ...current, llmProviders: current.llmProviders.map((entry) => entry.id === selectedProvider.id ? { ...entry, name: value } : entry) }));
            }} /></label>
            <BaseUrlField service={selectedProvider.service} value={selectedProvider.url} onChange={(url) => setDraft((current) => ({ ...current, llmProviders: current.llmProviders.map((entry) => entry.id === selectedProvider.id ? { ...entry, url } : entry) }))} />
            {isDecisionService(selectedProvider.service) && <DecisionImageFormatField value={selectedProvider.decisionImageFormat ?? LLM_DECISION_DEFAULT_IMAGE_FORMAT} onChange={(decisionImageFormat) => setDraft((current) => ({ ...current, llmProviders: current.llmProviders.map((entry) => entry.id === selectedProvider.id ? { ...entry, decisionImageFormat } : entry) }))} />}
            {selectedProvider.service === "vertex" ? <JsonField label="서비스 계정 JSON" value={apiKeys[selectedProvider.id] ?? ""} credential onChange={(value) => setApiKeys((keys) => ({ ...keys, [selectedProvider.id]: value }))} /> :
              <CredentialField label="API 키" value={apiKeys[selectedProvider.id] ?? ""} onChange={(value) => setApiKeys((keys) => ({ ...keys, [selectedProvider.id]: value }))} />}
            <NumberField label="동시 요청 수" value={selectedProvider.maxConcurrency} min={1} max={20} onChange={(maxConcurrency) => setDraft((current) => ({ ...current, llmProviders: current.llmProviders.map((entry) => entry.id === selectedProvider.id ? { ...entry, maxConcurrency } : entry) }))} help="같은 프로바이더를 선택한 LLM의 합계 상한입니다." />
          </div>
        </Panel>}
      </div>
    </div>
    <div className="llm-tab-panel" id="llm-panel-settings" role="tabpanel" aria-labelledby="llm-tab-settings" hidden={tab !== "settings"}>
    <Panel title={`${llmSlotLabel(slot.id)} 설정`} aside={<button type="button" className="button secondary" onClick={() => setTesting(true)}><FlaskConical size={15} />테스트</button>}>
      <div className="llm-slot-list" aria-label="LLM 선택">
        {draft.llms.map((entry) => {
          const entryIsSp = Boolean(llmSpProfile(entry.id));
          const entryIsRisu = isRisuSlot(entry.id);
          const entryIsDecision = isDecisionSlot(entry.id);
          const entrySpWorkflow = entryIsSp ? llmSpWorkflow(entry.local_workflow) : null;
          const providerName = entryIsSp
            ? "ComfyUI 워크플로우"
            : entryIsRisu
              ? "RisuAI 플러그인 브리지"
              : draft.llmProviders.find((provider) => provider.id === entry.providerId)?.name || "프로바이더 미선택";
          const subtitle = entrySpWorkflow
            ? `${entrySpWorkflow.workflow_name} · ${llmSpReasoningSummary(entry)}`
            : entry.alias || entry.model || (entryIsRisu ? risuModelModeLabel(entry.risu_model_mode) : "모델 미설정");
          return <button key={entry.id} type="button" className={`llm-slot ${entryIsDecision ? "llm-slot-decision " : ""}${entry.id === slot.id ? "selected" : ""}`}
            aria-pressed={entry.id === slot.id} onClick={() => setSelected(entry.id)}>
            <strong>{llmSlotLabel(entry.id)}<span className={`llm-dot ${entryIsSp || entryIsRisu || entry.model && entry.providerId ? "configured" : ""}`} /></strong>
            <span title={subtitle}>{subtitle}</span>
            <span className="llm-slot-provider" title={providerName}><KeyRound size={12} aria-hidden="true" /><span>{providerName}</span></span>
          </button>;
        })}
      </div>
          {spProfile && spWorkflow ? <div className="panel-body form-stack">
            <label className="field">워크플로우
              <select value={spWorkflow.id} onChange={(event) => {
                const nextWf = llmSpWorkflow(event.target.value);
                const patch: Partial<LlmSlot> = {
                  local_workflow: nextWf.id,
                  model: nextWf.workflow_name,
                };
                if ((slot.context_size ?? llmSp.context_size) === spWorkflow.default_context_size) {
                  patch.context_size = nextWf.default_context_size;
                }
                edit(patch);
              }}>
                {llmSp.workflows.map((wf) => {
                  const status = localWorkflowInstallState[wf.id];
                  const suffix = status && !status.installed ? " (미설치)" : "";
                  return <option key={wf.id} value={wf.id}>{wf.workflow_name}{suffix}</option>;
                })}
              </select>
              {localWorkflowInstallState[spWorkflow.id] && !localWorkflowInstallState[spWorkflow.id].installed
                ? <span className="field-help">선택한 워크플로우 또는 필수 모델이 아직 설치되지 않았습니다. 워크플로우 관리에서 설치한 뒤 사용하세요.</span>
                : <span className="field-help">워크플로우 관리에서 필요한 모델만 설치하거나 정리해 디스크 용량을 관리할 수 있습니다.</span>}
            </label>
            <div className="llm-fields">
              <label className="field">별칭<input readOnly value={spProfile.alias} /></label>
              {spUsesEffort ? (
                <label className="field">추론 강도
                  <select value={spReasoningEffort} onChange={(event) => edit({ local_reasoning_effort: event.target.value as LocalReasoningEffort })}>
                    {llmSp.reasoning_efforts.map((effort) => (
                      <option key={effort.id} value={effort.id}>{effort.label}</option>
                    ))}
                  </select>
                  <span className="field-help">Qwen4 공식 추론 강도(off·low·high·xhigh)로 사고 깊이를 조절합니다.</span>
                </label>
              ) : <>
                <label className="field">추론 모드
                  <select value={spThinkingMode} onChange={(event) => edit({ local_thinking_mode: event.target.value as "off" | "on" })}>
                    {llmSp.thinking_modes.map((mode) => (
                      <option key={mode.id} value={mode.id}>{mode.label}</option>
                    ))}
                  </select>
                </label>
                {spThinkingMode === "on" ? <label className="field">추론 토큰 한도
                  <select value={slot.reasoning_budget_tokens || spProfile.reasoning_budget_tokens} onChange={(event) => edit({ reasoning_budget_tokens: Number(event.target.value) })}>
                    {llmSp.reasoning_budgets.map((budget) => <option key={budget} value={budget}>{budget.toLocaleString("ko-KR")}토큰</option>)}
                  </select>
                </label> : <label className="field">추론 토큰 한도<input readOnly value="사용 안 함" /></label>}
              </>}
              <label className="field">모델<input readOnly value={spWorkflow.model_name} /></label>
              <label className="field">양자화<input readOnly value={spWorkflow.quantization} /></label>
              <label className="field">컨텍스트
                <select value={slot.context_size ?? spWorkflow.default_context_size} onChange={(event) => edit({ context_size: Number(event.target.value) })}>
                  {llmSp.context_size_options.map((contextSize) => (
                    <option key={contextSize} value={contextSize}>{contextSize / 1024}K{contextSize === spWorkflow.default_context_size ? " (기본값)" : ""}</option>
                  ))}
                </select>
                <span className="field-help">입력·추론·응답을 포함한 한도입니다. 크게 설정할수록 메모리를 더 사용합니다.</span>
              </label>
              {spSupportsVisionDevice ? (
                <label className="field">비전 처리
                  <select value={spVisionDevice} onChange={(event) => edit({ local_vision_device: event.target.value as LocalVisionDevice })}>
                    {llmSp.vision_devices.map((item) => (
                      <option key={item.id} value={item.id}>{item.label}</option>
                    ))}
                  </select>
                  <span className="field-help">GPU는 이미지를 1초 미만으로 처리하지만 VRAM 약 1.2~1.7GB를 사용합니다. CPU는 VRAM을 절약하고 대기열 선행 프리캐시를 사용합니다. 변경 시 다음 요청부터 적용됩니다.</span>
                </label>
              ) : null}
              {spWorkflow.supports_vram_headroom ? (
                <NumberField key={`${slot.id}-${slot.vram_headroom_mib ?? llmSp.vram_headroom_mib}`} label="VRAM 여유 목표 (MiB)"
                  value={slot.vram_headroom_mib ?? llmSp.vram_headroom_mib} max={llmSp.vram_headroom_max_mib}
                  onChange={(vram_headroom_mib) => edit({ vram_headroom_mib })}
                  help="모델을 불러올 때 GPU에 남겨 둘 메모리의 목표값입니다. 다음 요청부터 적용됩니다." />
              ) : (
                <label className="field">메모리 관리
                  <input readOnly value="자동 (VRAM · RAM · SSD)" />
                  <span className="field-help">Strata가 GPU VRAM·시스템 RAM·SSD 배치를 자동 관리하며, 그림 작업이나 모델 전환 시 즉시 해제합니다.</span>
                </label>
              )}
              <label className="field">응답 방식<input readOnly value="스트리밍" /></label>
            </div>
            <p className="field-help">Comfy #1에서 선택한 로컬 LLM 워크플로우로 응답합니다. 이미지는 선택 사항이며 최대 {llmSp.max_images}장까지 전달할 수 있습니다. 응답 후 모델을 유지하고, 같은 Comfy #1에서 그림 작업을 시작하거나 다른 로컬 LLM으로 전환할 때 VRAM과 RAM을 자동으로 해제합니다.</p>
          </div> : risuSlot ? <div className="panel-body form-stack" key={slot.id}>
            <div className="setting-row no-top">
              <div>
                <strong>
                  RisuAI 플러그인 연결 상태{" "}
                  <Badge tone={risuStatus?.connected ? "green" : risuStatus && risuStatus.clients > 0 ? "rose" : "neutral"}>
                    {risuStatus?.connected
                      ? `연결됨 (${risuStatus.supported_clients}개 탭)`
                      : risuStatus && risuStatus.clients > 0
                        ? "runLLMModel 미지원"
                        : "연결 대기 중"}
                  </Badge>
                </strong>
                <p>
                  {risuStatus?.connected
                    ? `플러그인 v${risuStatus.plugin_version || "?"} · 처리 중 ${risuStatus.active_jobs}건 · 누적 완료 ${risuStatus.completed_count}건${risuStatus.last_model ? ` · 최근 모델: ${risuStatus.last_model}` : ""}`
                    : "RisuAI 탭을 열고 「soya comfy 플러그인」 → 「설정」 탭에서 「공방 LLM 중계」를 켜면 자동 연결됩니다."}
                </p>
                {risuStatus?.last_error && <p className="llm-field-error">최근 중계 오류: {risuStatus.last_error}</p>}
              </div>
              <button type="button" className="button secondary" disabled={risuStatusLoading} onClick={() => void loadRisuStatus()}>
                <RefreshCw size={14} />{risuStatusLoading ? "확인 중…" : "상태 새로고침"}
              </button>
            </div>
            <div className="llm-fields">
              <label className="field">Risu 호출 대상
                <select value={slot.risu_model_mode} onChange={(e) => edit({ risu_model_mode: e.target.value as "model" | "submodel" })}>
                  <option value="model">Risu 메인 모델 (model)</option>
                  <option value="submodel">Risu 보조 모델 (submodel)</option>
                </select>
                <span className="field-help">고정 모델 ID를 비워두면 Risu에서 선택한 메인 또는 보조 모델 설정을 그대로 사용합니다.</span>
              </label>
              <label className="field">고정 모델 ID (선택)
                <input value={slot.model} onChange={(e) => edit({ model: e.target.value })} placeholder="비워두면 Risu 현재 모델 사용 (예: pluginmodel:::[PM] ...)" />
                <span className="field-help">특정 모델이나 Provider Manager 모델을 강제 지정하려면 Risu의 정확한 모델 ID(staticModel)를 입력하세요.</span>
              </label>
              <label className="field">별칭 (선택)
                <input value={slot.alias} onChange={(e) => edit({ alias: e.target.value })} placeholder="비워두면 Risu 호출 대상 또는 모델 ID 표시" />
              </label>
            </div>
            <div>
              {toggle("stream", "스트리밍", "응답을 실시간으로 받아 LLM로그창에 표시합니다.")}
              {toggle("vision_compress", "비전 이미지 압축", "브리지 전송 용량을 줄이기 위해 이미지를 WebP로 압축해 전달합니다.")}
            </div>
            <div className="llm-fields">
              <NumberField label="스트림 무응답 제한(초)" value={slot.stream_idle_timeout_seconds} onChange={(stream_idle_timeout_seconds) => edit({ stream_idle_timeout_seconds })} max={3600} timeout help="0은 비활성화, 그 외에는 10~3600초입니다." />
            </div>
            <p className="field-help">RisuAI Plugin API v3의 통합 모델 라우터(runLLMModel)를 통해 실행되므로 별도 API 키나 IPC 허용 설정 없이 Yumi Provider Manager, Copilot Manager, 기본 프로바이더를 모두 사용할 수 있습니다. Temperature·토큰 한도·추론 강도 등은 RisuAI 쪽 모델 설정을 따릅니다.</p>
          </div> : decisionSlot ? <div className="panel-body form-stack" key={slot.id}>
            <div className="llm-fields">
              <label className="field">프로바이더
                <select value={slot.providerId} onChange={(e) => edit({ providerId: e.target.value })}>
                  <option value="">프로바이더를 선택하세요</option>
                  {decisionProviders.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
                </select>
                {!decisionProviders.length && <span className="field-help">프로바이더 공통 설정에서 커스텀 판단모델 URL 프로바이더를 추가하세요.</span>}
              </label>
              <label className="field">모델명
                <input value={slot.model} onChange={(e) => edit({ model: e.target.value })} placeholder={LLM_DECISION_DEFAULT_MODEL} />
                <span className="field-help">예: clef:cloud 등 연결한 프로바이더의 판단 모델 ID를 입력하세요.</span>
              </label>
              <label className="field">별칭 (선택)
                <input value={slot.alias} onChange={(e) => edit({ alias: e.target.value })} placeholder="비워두면 모델명 사용" />
              </label>
              <label className="field">응답 방식
                <input readOnly value="단일 패스 · System One (/v1/systemone)" />
              </label>
            </div>
            <div>
              {toggle("vision_compress", "비전 이미지 압축", "이미지를 WebP로 압축해 전송합니다.")}
            </div>
            <div className="llm-fields">
              <NumberField label="요청 제한 시간(초)" value={slot.stream_idle_timeout_seconds} onChange={(stream_idle_timeout_seconds) => edit({ stream_idle_timeout_seconds })} max={3600} timeout help="0은 기본 제한 시간(300초), 그 외에는 10~3600초입니다." />
            </div>
            <JsonField label="Custom Headers (JSON)" value={slot.custom_headers} onChange={(custom_headers) => edit({ custom_headers })} headers />
            <p className="field-help">System One API (/v1/systemone) 호환 프로바이더를 호출하는 판단 전용 모델 카드입니다. 텍스트·JSON·이미지(최대 4장) 상태를 기준으로 예/아니오(noul)·선택(choice)·점수(score) 질문의 확률과 선택 결과를 단일 패스로 반환합니다. 스트리밍·Temperature·출력 토큰 설정은 사용하지 않습니다.</p>
          </div> : <div className="panel-body form-stack" key={slot.id}>
            <div className="llm-fields">
              <label className="field">프로바이더
                <select value={slot.providerId} onChange={(e) => edit({ providerId: e.target.value })}>
                  <option value="">프로바이더를 선택하세요</option>
                  {chatProviders.map((entry) => <option key={entry.id} value={entry.id}>{entry.name}</option>)}
                </select>
              </label>
              <label className="field">모델명<input value={slot.model} onChange={(e) => edit({ model: e.target.value })} placeholder="사용할 모델의 정확한 ID" /></label>
              <label className="field">별칭 (선택)<input value={slot.alias} onChange={(e) => edit({ alias: e.target.value })} placeholder="비워두면 모델명 사용" /></label>
            </div>
            <div>
              {toggle("stream", "스트리밍", "응답을 실시간으로 받아 LLM로그창에 표시합니다.")}
              {toggle("vision_compress", "비전 이미지 압축", "이미지를 WebP로 압축해 전송합니다.")}
              {gemini && toggle("gemini_base64", "Gemini/Vertex Base64 송수신", "텍스트를 Base64로 전송하고 응답을 복호화합니다.")}
              {gemini && <div className="setting-row llm-token-saving" role="group" aria-label="토큰 절약">
                <div><strong>토큰 절약</strong><p>대화 내용을 선택한 형식으로 변환해 전송합니다.</p></div>
                <div className="llm-token-saving-controls">
                  <label className="field">토큰 절약 형식<select disabled={!slot.pdf_prompt} value={slot.pdf_prompt_format} onChange={(e) => edit({ pdf_prompt_format: e.target.value as "pdf" | "image" })}><option value="pdf">PDF</option><option value="image">이미지</option></select></label>
                  <Toggle label="토큰 절약" checked={slot.pdf_prompt} onChange={(pdf_prompt) => edit({ pdf_prompt })} />
                </div>
              </div>}
              {gemini && slot.pdf_prompt && slot.pdf_prompt_format === "image" && <div className="llm-image-pdf-settings" role="group" aria-label="Gemini PDF (이미지) 변환 설정">
                <div className="setting-row no-top">
                  <div><strong>Gemini PDF (이미지) 변환 설정</strong><p>지침과 대화를 글자 그림으로 그린 PDF로 전송합니다. 원본 시스템 프롬프트 보존을 켜면 첫 시스템 지침은 PDF가 아닌 텍스트로 전달됩니다.</p></div>
                  <button type="button" className="button secondary" onClick={resetImagePdf}>렌더링 초기화</button>
                </div>
                <div className="llm-fields">
                  <label className="field">미디어 해상도<select value={slot.pdf_image_media_resolution} onChange={(e) => edit({ pdf_image_media_resolution: e.target.value as LlmSlot["pdf_image_media_resolution"] })}>
                    <option value="low">낮음</option><option value="medium">중간</option><option value="high">높음</option>
                  </select></label>
                  <label className="field">줄바꿈 처리<select value={slot.pdf_image_newline} onChange={(e) => edit({ pdf_image_newline: e.target.value as LlmSlot["pdf_image_newline"] })}>
                    <option value="actual">실제 줄바꿈</option><option value="collapse">공백으로 합치기</option>
                  </select></label>
                  <label className="field">이모지<select value={slot.pdf_image_emoji} onChange={(e) => edit({ pdf_image_emoji: e.target.value as LlmSlot["pdf_image_emoji"] })}>
                    <option value="keep">그대로 그리기</option><option value="strip">제거</option>
                  </select></label>
                  <NumberField key={`${slot.id}-${imagePdfReset}-page-width`} label="페이지 폭 (px)" value={slot.pdf_image_page_width} min={256} max={4096} onChange={(pdf_image_page_width) => edit({ pdf_image_page_width })} />
                  <NumberField key={`${slot.id}-${imagePdfReset}-page-height`} label="페이지 높이 (px)" value={slot.pdf_image_page_height} min={256} max={4096} onChange={(pdf_image_page_height) => edit({ pdf_image_page_height })} />
                  <NumberField key={`${slot.id}-${imagePdfReset}-margin`} label="여백 (px)" value={slot.pdf_image_margin} min={0} max={256} onChange={(pdf_image_margin) => edit({ pdf_image_margin })} />
                  <NumberField key={`${slot.id}-${imagePdfReset}-font-size`} label="글자 크기 (px)" value={slot.pdf_image_font_size} min={6} max={128} onChange={(pdf_image_font_size) => edit({ pdf_image_font_size })} />
                  <NumberField key={`${slot.id}-${imagePdfReset}-line-spacing`} label="줄 간격 (배)" value={slot.pdf_image_line_spacing} min={0.8} max={3} step={0.1} onChange={(pdf_image_line_spacing) => edit({ pdf_image_line_spacing })} />
                </div>
                <div className="llm-fields">
                  <label className="field">글꼴<input value={slot.pdf_image_font_family} onChange={(e) => edit({ pdf_image_font_family: e.target.value })} /></label>
                  <label className="field">줄 나눔<select value={slot.pdf_image_line_break} onChange={(e) => edit({ pdf_image_line_break: e.target.value as LlmSlot["pdf_image_line_break"] })}>
                    <option value="character">글자 단위</option><option value="word">단어 단위</option>
                  </select></label>
                  <label className="field">색 처리<select value={slot.pdf_image_color_mode} onChange={(e) => edit({ pdf_image_color_mode: e.target.value as LlmSlot["pdf_image_color_mode"] })}>
                    <option value="grayscale">항상 회색조</option><option value="auto">자동</option>
                  </select></label>
                </div>
                <div className="setting-row">
                  <div><strong>원본 시스템 프롬프트 보존</strong><p>첫 번째 시스템 프롬프트를 PDF로 변환하지 않고 텍스트로 보존합니다. 지침 이해 능력이 떨어질 때 켜세요.</p></div>
                  <Toggle label="원본 시스템 프롬프트 보존" checked={slot.pdf_image_preserve_system_prompt} onChange={(pdf_image_preserve_system_prompt) => edit({ pdf_image_preserve_system_prompt })} />
                </div>
              </div>}
            </div>
            <div className="llm-fields">
              <NumberField label="최대 출력 토큰" value={slot.max_tokens} onChange={(max_tokens) => edit({ max_tokens })} help="0은 공급자 기본값을 사용합니다." />
              <NumberField label="스트림 무응답 제한(초)" value={slot.stream_idle_timeout_seconds} onChange={(stream_idle_timeout_seconds) => edit({ stream_idle_timeout_seconds })} max={3600} timeout help="0은 비활성화, 그 외에는 10~3600초입니다." />
              <label className="field">Reasoning 프리셋<select value={slot.reasoning_preset} onChange={(e) => edit({ reasoning_preset: e.target.value as LlmSlot["reasoning_preset"] })}>
                {["gemini", "custom"].map((value) => <option key={value} value={value}>{value}</option>)}
              </select></label>
              <label className="field">추론 강도<select value={slot.reasoning_effort} onChange={(e) => edit({ reasoning_effort: e.target.value })}>
                {["", "none", "minimal", "low", "medium", "high", "xhigh"].map((value) => <option key={value} value={value}>{value || "기본값"}</option>)}
                {!["", "none", "minimal", "low", "medium", "high", "xhigh"].includes(slot.reasoning_effort) && <option value={slot.reasoning_effort}>{slot.reasoning_effort}</option>}
              </select></label>
              <NumberField label="Thinking 토큰 예산" value={slot.reasoning_budget_tokens} min={-1} onChange={(reasoning_budget_tokens) => edit({ reasoning_budget_tokens })} help="-1은 자동, 0은 서비스 기본 동작입니다." />
              <NumberField label="Temperature" value={slot.temperature} max={2} step={0.1} onChange={(temperature) => edit({ temperature })} />
            </div>
            <JsonField label="Custom Body (JSON)" value={slot.custom_body} onChange={(custom_body) => edit({ custom_body })} />
            <JsonField label="Custom Headers (JSON)" value={slot.custom_headers} onChange={(custom_headers) => edit({ custom_headers })} headers />
          </div>}
        </Panel>
    </div>
    <div className="llm-tab-panel" id="llm-panel-routing" role="tabpanel" aria-labelledby="llm-tab-routing" hidden={tab !== "routing"}>
      <LlmRoutingPanel draft={draft} setDraft={setDraft} />
    </div>
    {testing && <LlmTestModal slot={slot} provider={provider} isSaved={isSaved} revision={revision} onClose={() => setTesting(false)} />}
    {deletingProvider && <Modal title="프로바이더 삭제" onClose={() => setDeletingId(null)}>
      <div className="form-stack">
        <p><strong>{deletingProvider.name}</strong> 설정과 API 키를 삭제합니다.</p>
        {affectedSlots.length > 0 && <p>{affectedSlots.map((entry) => llmSlotLabel(entry.id)).join(", ")}의 프로바이더 선택이 해제됩니다. 모델명과 생성 옵션은 유지되며, 사용하려면 다른 프로바이더를 선택해야 합니다.</p>}
        <div className="form-actions">
          <button type="button" className="button" onClick={() => setDeletingId(null)}>취소</button>
          <button type="button" className="button danger" onClick={() => {
            const id = deletingProvider.id;
            setDraft((current) => ({ ...current,
              llmProviders: current.llmProviders.filter((entry) => entry.id !== id),
              llms: current.llms.map((entry) => entry.providerId === id ? { ...entry, providerId: "" } : entry),
            }));
            setApiKeys((keys) => { const next = { ...keys }; delete next[id]; return next; });
            setDeletingId(null);
          }}>삭제</button>
        </div>
      </div>
    </Modal>}
    {adding && <Modal title="프로바이더 추가" onClose={() => setAdding(false)}><form className="form-stack" onSubmit={(e) => {
      e.preventDefault(); if (!newService || !keyValid || !validBaseUrl(newUrl)) return;
      const id = `provider-${crypto.randomUUID()}`;
      let providerName = name.trim() || serviceName(newService);
      if (!name.trim()) {
        let number = 2;
        while (draft.llmProviders.some((entry) => entry.name === providerName)) providerName = `${serviceName(newService)} · ${number++}`;
      }
      setDraft((current) => ({ ...current, llmProviders: [...current.llmProviders, { id, name: providerName, service: newService, url: newUrl, ...(isDecisionService(newService) ? { decisionImageFormat: newDecisionImageFormat } : {}), maxConcurrency: newConcurrency }] }));
      setApiKeys((keys) => ({ ...keys, [id]: newKey }));
      setSelectedProviderId(id);
      setAdding(false);
    }}>
      <ServiceField value={newService} onChange={(service) => { setNewService(service); setNewUrl(""); setNewDecisionImageFormat(LLM_DECISION_DEFAULT_IMAGE_FORMAT); setNewKey(""); setKeyValid(true); }} />
      {newService && <>
        <label className="field">프로바이더 이름 (선택)<input value={name} maxLength={128} onChange={(e) => setName(e.target.value)} placeholder={serviceName(newService)} /></label>
        <BaseUrlField service={newService} value={newUrl} onChange={setNewUrl} />
        {isDecisionService(newService) && <DecisionImageFormatField value={newDecisionImageFormat} onChange={setNewDecisionImageFormat} />}
        {newService === "vertex" ? <JsonField key={newService} label="서비스 계정 JSON" value={newKey} credential onChange={setNewKey} onValidityChange={setKeyValid} /> :
          <CredentialField label="API 키" value={newKey} onChange={setNewKey} />}
        <NumberField label="동시 요청 수" value={newConcurrency} min={1} max={20} onChange={setNewConcurrency} />
      </>}
      <div className="form-actions"><button type="button" className="button" onClick={() => setAdding(false)}>취소</button><button type="submit" className="button primary" disabled={!newService || !keyValid || !validBaseUrl(newUrl)}>추가</button></div>
    </form></Modal>}
  </div>;
}
