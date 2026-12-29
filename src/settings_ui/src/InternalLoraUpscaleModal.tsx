import { useEffect, useMemo, useRef, useState } from "react";
import { Modal } from "./components";
import { contextParams, imageUrl, loraRequest, query, type LoraContext, type LoraData } from "./internalLora";

export type BotUpscaleRow = {
  card: LoraData;
  image: LoraData;
  key: string;
};

type UpscaleOptions = {
  python_ready: boolean;
  default_target_mp: number;
  min_target_mp: number;
  max_target_mp: number;
  default_model: string;
  models: { id: string; name: string; size: number }[];
  blocker: string;
};

const PRESET_MP_VALUES = ["1", "1.5", "2"];
const STAGE_LABELS: Record<string, string> = {
  starting: "준비 중",
  running: "업스케일링 진행 중",
  yielding: "ComfyUI 작업 완료 대기 중",
  cancelling: "중단 요청 중",
  done: "완료",
  cancelled: "중단됨",
  error: "실패",
};

function computePreviewSize(width: number, height: number, targetMp: number, stride = 16): [number, number] {
  const targetArea = Math.round(targetMp * 1024 * 1024);
  const aspect = width / height;
  const approxW = Math.sqrt(targetArea * aspect);
  const baseW = Math.max(stride, Math.round(approxW / stride) * stride);
  let best: [number, number, number] | null = null;
  for (const dw of [-2 * stride, -stride, 0, stride, 2 * stride]) {
    const tw = Math.max(stride, baseW + dw);
    const thIdeal = tw / aspect;
    for (const th of [
      Math.max(stride, Math.floor(thIdeal / stride) * stride),
      Math.max(stride, Math.ceil(thIdeal / stride) * stride),
    ]) {
      const area = tw * th;
      if (area > targetArea || area < Math.floor(targetArea * 0.94)) continue;
      const arErr = Math.abs(tw / th - aspect) / aspect;
      const areaErr = Math.abs(area - targetArea) / targetArea;
      const score = arErr * 4.0 + areaErr * 0.25;
      if (!best || score < best[0]) best = [score, tw, th];
    }
  }
  if (!best) {
    return [
      Math.max(stride, Math.floor(Math.sqrt(targetArea * aspect) / stride) * stride),
      Math.max(stride, Math.floor(Math.sqrt(targetArea / aspect) / stride) * stride),
    ];
  }
  return [best[1], best[2]];
}

function needsUpscaleClient(width: number, height: number, targetMp: number): boolean {
  if (!(width > 0 && height > 0)) return true;
  const targetArea = Math.round(targetMp * 1024 * 1024);
  if (width * height >= Math.floor(targetArea * 0.94)) return false;
  const [tw, th] = computePreviewSize(width, height, targetMp);
  return tw * th > width * height;
}

function buildScopeKey(context: LoraContext, test: boolean): string {
  if (context.category === "asset") return `asset:${context.project.character || ""}:${context.project.name}:${test ? "test" : "train"}`;
  if (context.category === "style") return `style:${context.project.id || ""}:${test ? "test" : "train"}`;
  return `bot:${context.project.bot || ""}:${context.project.name}`;
}

export function InternalLoraUpscaleModal({
  context,
  filenames = [],
  images = [],
  botRows,
  initialBotKeys,
  test = false,
  shared = false,
  title = "이미지 업스케일링",
  onClose,
  onCompleted,
  notify,
}: {
  context: LoraContext;
  filenames?: string[];
  images?: LoraData[];
  botRows?: BotUpscaleRow[];
  initialBotKeys?: string[];
  test?: boolean;
  shared?: boolean;
  title?: string;
  onClose: () => void;
  onCompleted: () => Promise<void>;
  notify: (message: string) => void;
}) {
  const isBotPicker = !!botRows;
  const scopeKey = useMemo(() => buildScopeKey(context, test), [context.category, context.project.character, context.project.bot, context.project.id, context.project.name, test]);
  const [options, setOptions] = useState<UpscaleOptions | null>(null);
  const [optionsError, setOptionsError] = useState("");
  const [sizePreset, setSizePreset] = useState("1");
  const [customMp, setCustomMp] = useState("1.0");
  const [modelId, setModelId] = useState("");
  const [selectedBotKeys, setSelectedBotKeys] = useState<string[]>(() => initialBotKeys ?? (botRows ? botRows.map(row => row.key) : []));
  const [state, setState] = useState<LoraData | null>(null);
  const [jobId, setJobId] = useState("");
  const [error, setError] = useState("");
  const [starting, setStarting] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [pollRevision, setPollRevision] = useState(0);
  const handledJobRef = useRef("");
  const onCompletedRef = useRef(onCompleted); onCompletedRef.current = onCompleted;
  const notifyRef = useRef(notify); notifyRef.current = notify;

  useEffect(() => {
    const controller = new AbortController();
    setOptionsError("");
    void loraRequest("internal-lora/upscale/options", undefined, controller.signal)
      .then(result => {
        if (controller.signal.aborted) return;
        const data = result as UpscaleOptions;
        setOptions(data);
        setModelId(current => current || data.default_model || "");
        const defaultMp = String(data.default_target_mp || 1);
        if (PRESET_MP_VALUES.includes(defaultMp)) setSizePreset(defaultMp);
        else { setSizePreset("custom"); setCustomMp(defaultMp); }
      })
      .catch(cause => { if (!controller.signal.aborted) setOptionsError((cause as Error).message); });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let timer: number;
    const poll = async () => {
      try {
        const result = await loraRequest(`internal-lora/upscale/status?${query({ scope_key: scopeKey, job_id: jobId })}`, undefined, controller.signal);
        if (controller.signal.aborted) return;
        setState(result);
        if (result.id && !jobId) setJobId(result.id);
        if (result.status === "running" || result.busy_other_scope) {
          timer = window.setTimeout(poll, result.status === "running" ? 700 : 1500);
        }
      } catch (cause) {
        if (!controller.signal.aborted) {
          setError((cause as Error).message);
          timer = window.setTimeout(poll, 2500);
        }
      }
    };
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [scopeKey, jobId, pollRevision]);

  useEffect(() => {
    if (!state?.id) return;
    if (handledJobRef.current === state.id) return;
    if (state.status === "done" || (state.status === "cancelled" && state.upscaled > 0)) {
      handledJobRef.current = state.id;
      const parts = [`업스케일 ${state.upscaled || 0}장`, `건너뜀 ${state.skipped || 0}장`];
      if (state.failed > 0) parts.push(`실패 ${state.failed}장`);
      notifyRef.current(`${state.status === "done" ? "업스케일링 완료" : "업스케일링 중단"}: ${parts.join(", ")}`);
      void onCompletedRef.current();
    }
  }, [state]);

  const minMp = options?.min_target_mp ?? 0.25;
  const maxMp = options?.max_target_mp ?? 4.0;
  const targetMp = sizePreset === "custom" ? Number(customMp) : Number(sizePreset);
  const validTargetMp = Number.isFinite(targetMp) && targetMp >= minMp && targetMp <= maxMp;
  const running = state?.status === "running";
  const busyOther = !!state?.busy_other_scope;
  const disabledControls = starting || running;

  const selectedBotSet = useMemo(() => new Set(selectedBotKeys), [selectedBotKeys]);
  const selectedBotRows = useMemo(() => (botRows || []).filter(row => selectedBotSet.has(row.key)), [botRows, selectedBotSet]);
  const targetCount = isBotPicker ? selectedBotRows.length : filenames.length;

  const sizeBreakdown = useMemo(() => {
    if (!validTargetMp) return null;
    const list = isBotPicker ? selectedBotRows.map(row => row.image) : images;
    const known = list.filter(image => image.width > 0 && image.height > 0);
    if (!known.length) return null;
    const needCount = known.filter(image => needsUpscaleClient(image.width, image.height, targetMp)).length;
    return { known: known.length, needCount, skipCount: known.length - needCount };
  }, [isBotPicker, selectedBotRows, images, targetMp, validTargetMp]);

  const previewExamples = useMemo(() => {
    if (!validTargetMp) return "";
    const samples: [string, number, number][] = [["1:1", 1024, 1024], ["2:3", 2, 3], ["4:3", 4, 3]];
    return samples.map(([label, w, h]) => {
      const [tw, th] = computePreviewSize(w, h, targetMp);
      return `${label} → ${tw}×${th}`;
    }).join(" · ");
  }, [targetMp, validTargetMp]);

  const canStart = !disabledControls && !busyOther && !options?.blocker && !optionsError && !!options && validTargetMp && !!modelId && targetCount > 0;

  async function startUpscale() {
    if (!canStart) return;
    setStarting(true); setError("");
    try {
      const payload: LoraData = {
        category: context.category,
        ...contextParams(context),
        target_mp: targetMp,
        model_id: modelId,
      };
      if (isBotPicker) {
        payload.targets = selectedBotRows.map(({ card, image }) => ({
          character: card.name,
          visual_card_id: card.visual_card_id || "",
          filename: image.filename,
          test: false,
          shared: false,
        }));
      } else {
        payload.test = test;
        payload.shared = shared;
        payload.filenames = filenames;
      }
      const result = await loraRequest("internal-lora/upscale/start", payload);
      setState(result);
      setJobId(result.job_id || result.id || "");
      setPollRevision(value => value + 1);
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setStarting(false);
    }
  }

  async function cancelUpscale() {
    if (!running || cancelling) return;
    setCancelling(true); setError("");
    try {
      const result = await loraRequest("internal-lora/upscale/cancel", { scope_key: scopeKey, job_id: state?.id || jobId });
      setState(result);
      setPollRevision(value => value + 1);
    } catch (cause) {
      setError((cause as Error).message);
    } finally {
      setCancelling(false);
    }
  }

  const statusText = state && state.status !== "idle"
    ? `${STAGE_LABELS[state.stage] || STAGE_LABELS[state.status] || state.status}${state.total > 0 ? ` · ${state.done || 0} / ${state.total}장 · 변환 ${state.upscaled || 0}장 · 건너뜀 ${state.skipped || 0}장${state.failed > 0 ? ` · 실패 ${state.failed}장` : ""}` : ""}`
    : "";

  const controls = <>
    <div className="internal-lora-upscale-fields">
      <label className="field">타겟 스케일링 사이즈
        <select value={sizePreset} disabled={disabledControls} onChange={event => setSizePreset(event.target.value)}>
          <option value="1">1 MP (기본 · 1024×1024 기준)</option>
          <option value="1.5">1.5 MP (1224×1224 기준)</option>
          <option value="2">2 MP (1414×1414 기준)</option>
          <option value="custom">직접 입력 (MP)</option>
        </select>
      </label>
      {sizePreset === "custom" && <label className="field">목표 해상도 (MP)
        <input type="number" min={minMp} max={maxMp} step={0.1} value={customMp} disabled={disabledControls} onChange={event => setCustomMp(event.target.value)} />
      </label>}
      <label className="field">업스케일 모델
        <select value={modelId} disabled={disabledControls || !options?.models.length} onChange={event => setModelId(event.target.value)}>
          {!options?.models.length && <option value="">사용 가능한 모델 없음</option>}
          {options?.models.map(model => <option key={model.id} value={model.id}>{model.name}</option>)}
        </select>
      </label>
    </div>
    {previewExamples && <p className="field-help">예상 크기: {previewExamples}</p>}
    <p className="field-help">원본 비율을 유지하며 16배수로 맞춥니다. 이미 목표 해상도 이상인 이미지는 건너뜁니다.{!isBotPicker && ` · 선택한 이미지 ${targetCount}장`}{sizeBreakdown && ` (변환 예정 ${sizeBreakdown.needCount}장 · 건너뜀 예정 ${sizeBreakdown.skipCount}장)`}</p>
    {!validTargetMp && <p className="field-error" role="alert">타겟 스케일링 사이즈는 {minMp} MP 이상 {maxMp} MP 이하로 입력하세요.</p>}
    {!options && !optionsError && <p className="field-help" role="status">업스케일 환경을 확인하는 중입니다…</p>}
    {options?.blocker && <p className="field-error" role="alert">{options.blocker}</p>}
    {optionsError && <p className="field-error" role="alert">{optionsError}</p>}
    {busyOther && <p className="field-error" role="alert">다른 프로젝트에서 업스케일링이 진행 중입니다. 완료 후 다시 시도하세요.</p>}
    {statusText && state && <div className="internal-lora-upscale-status">
      <p role="status">{statusText}</p>
      {state.total > 0 && (running || state.status === "done") && <progress className="internal-lora-upscale-progress" max={state.total} value={state.done || 0} />}
      {state.current_filename && running && <small className="field-help">현재 파일: {state.current_filename}</small>}
      {state.last_item?.before && state.last_item?.after && state.last_item.action === "upscaled" && <small className="field-help">최근 변환: {state.last_item.filename} ({state.last_item.before[0]}×{state.last_item.before[1]} → {state.last_item.after[0]}×{state.last_item.after[1]})</small>}
    </div>}
    {state && Array.isArray(state.errors) && state.errors.length > 0 && <ul className="field-error internal-lora-upscale-errors">{(state.errors as string[]).map((msg, idx) => <li key={idx}>{msg}</li>)}</ul>}
    {(error || state?.error) && <p className="field-error" role="alert">{error || state?.error}</p>}
  </>;

  const footerActions = <div className="internal-lora-actions">
    {running ? <>
      <button type="button" className="button" disabled={cancelling} onClick={() => void cancelUpscale()}>{cancelling ? "중단 요청 중…" : "중단"}</button>
      <button type="button" className="button primary" disabled>진행 중…</button>
    </> : <>
      <button type="button" className="button" disabled={starting} onClick={onClose}>닫기</button>
      <button type="button" className="button primary" disabled={!canStart} onClick={() => void startUpscale()}>{starting ? "시작 중…" : "진행"}</button>
    </>}
  </div>;

  return <Modal
    title={title}
    onClose={onClose}
    closeDisabled={starting}
    working={starting || running}
    className={isBotPicker ? "internal-lora-modal internal-lora-picker-modal" : "internal-lora-modal internal-lora-upscale-modal"}
  >
    <div className="internal-lora-form">
      {controls}
      {isBotPicker && botRows && <>
        <div className="internal-lora-selection-summary">
          <label className="internal-lora-check">
            <input
              type="checkbox"
              checked={botRows.length > 0 && selectedBotRows.length === botRows.length}
              disabled={disabledControls || !botRows.length}
              ref={input => { if (input) input.indeterminate = selectedBotRows.length > 0 && selectedBotRows.length < botRows.length; }}
              onChange={event => setSelectedBotKeys(event.target.checked ? botRows.map(row => row.key) : [])}
            />
            <span>전체 선택</span>
          </label>
          <span className="internal-lora-selection-count" role="status">{selectedBotRows.length} / {botRows.length}장 선택</span>
        </div>
        <div className="internal-lora-picker-scroll">
          <div className="internal-lora-images">
            {botRows.map(({ card, image, key }) => {
              const checked = selectedBotSet.has(key);
              const skipPreview = validTargetMp && image.width > 0 && image.height > 0 && !needsUpscaleClient(image.width, image.height, targetMp);
              return <label key={key} className={`internal-lora-image internal-lora-image-choice${checked ? " selected" : ""}`}>
                <img src={imageUrl({ ...context, character: card }, image)} alt={`${card.name} · ${card.visual_card_label}`} loading="lazy" />
                <span className="internal-lora-image-caption">
                  <strong>{card.name} · {card.visual_card_label}</strong>
                  <span className="internal-lora-check">
                    <input type="checkbox" checked={checked} disabled={disabledControls} onChange={event => setSelectedBotKeys(current => event.target.checked ? [...current, key] : current.filter(value => value !== key))} />
                    <span>{image.filename}</span>
                  </span>
                  {image.width > 0 && image.height > 0 && <small className="internal-lora-image-resolution">{image.width} × {image.height}{skipPreview ? " · 건너뜀" : ""}</small>}
                </span>
              </label>;
            })}
          </div>
        </div>
      </>}
      {isBotPicker ? <div className="internal-lora-picker-footer"><span>{targetCount}장 선택</span>{footerActions}</div> : <div className="modal-actions">{footerActions}</div>}
    </div>
  </Modal>;
}
