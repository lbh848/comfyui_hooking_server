import { useEffect, useRef, useState } from "react";
import {
  Dice5,
  FlaskConical,
  Plus,
  RefreshCw,
  RotateCcw,
  SlidersHorizontal,
  Trash2,
} from "lucide-react";
import { Badge, Empty, Modal, Panel, Toggle } from "./components";
import { llmSlotLabel as sharedLlmSlotLabel } from "./llm";
import { SearchableSelect } from "./SearchableSelect";
import {
  IllustrationMaskLegend,
  IllustrationMaskOverlay,
  IllustrationPreviewImage,
} from "./IllustrationMaskPreview";
import { IllustrationLoading } from "./IllustBackups";
import { GenerationPresetEditor } from "./IllustBotGenerationSettings";
import { DrawingSettingsPresets } from "./IllustGenerationPresets";
import { useIllustrationModelSelection } from "./IllustrationModelSelection";
import { illustrationPresetFamily } from "./illustrationModels";
import {
  illustrationRequest,
  useIllustrationResource,
  type IllustrationData,
} from "./illustration";
import { IllustrationActivityFlame } from "./IllustrationFlowHistory";
import { useOptionalWorkshopScreen } from "./WorkshopNavigation";
import {
  subscribeLlmStreamsMonitor,
  subscribeQueueStatus,
  subscribeWorkshopEvents,
} from "./workshopEvents";
import { isFinishedQueueItem } from "./workQueue";
import { useWorkflowAutosave } from "./useWorkflowAutosave";
import { isMissingWorkflowFileError, WorkflowInstallShortcut } from "./WorkflowInstallShortcut";
import {
  MOSS_REF_DEFAULT_MEGAPIXELS,
  MOSS_REF_MAX_MEGAPIXELS,
  MOSS_REF_MIN_MEGAPIXELS,
  SNAPREF_DEFAULT_CACHE_MAX,
  SNAPREF_MAX_CACHE_MAX,
  SNAPREF_MIN_CACHE_MAX,
  referencePreprocessOptions,
} from "./referenceSettings";
import "./nai-compat.css";

type NaiConvertMode = "llm" | "mechanical" | "direct";

const convertModeOptions: readonly { value: NaiConvertMode; label: string }[] = [
  { value: "llm", label: "LLM 호출" },
  { value: "mechanical", label: "기계적 변환" },
  { value: "direct", label: "바로 넣기" },
];

function resolveConvertMode(
  rawMode?: unknown,
  legacyLlmEnabled?: boolean,
): NaiConvertMode {
  if (rawMode === "llm" || rawMode === "mechanical" || rawMode === "direct") {
    return rawMode;
  }
  return legacyLlmEnabled === false ? "direct" : "llm";
}

function formatConvertModeLabel(mode: NaiConvertMode): string {
  if (mode === "mechanical") return "기계적 변환";
  if (mode === "direct") return "바로 넣기";
  return "LLM 호출";
}

type NaiCompatSettings = {
  enabled: boolean;
  model_preset_id: string;
  output_mode: "general" | "manga";
  convert_mode: NaiConvertMode;
  llm_convert_enabled: boolean;
  artist_preset: string;
  artist_extra: string;
  quality_preset: string;
  quality_extra: string;
  background_preset: string;
  background_extra: string;
  negative_preset: string;
  negative_extra: string;
  sdxl_artist_preset: string;
  sdxl_quality_preset: string;
  sdxl_background_preset: string;
  sdxl_negative_preset: string;
  resolution_mode: "request" | "fixed";
  internal_resolution_scale: number;
  match_exact_request_size: boolean;
  fixed_width: number;
  fixed_height: number;
  seed_mode: "request" | "random" | "fixed";
  fixed_seed: number;
  moss_ref_strength: number;
  moss_ref_fidelity: number;
  moss_ref_megapixels: number;
  moss_ref_cache_max: number;
  anima_ref_preprocess: string;
  anima_ref_bbox_enabled: boolean;
  anima_ref_mode: "auto" | "char" | "cs";
  anima_ref_strength: number;
  anima_ref_fidelity: number;
  anima_ref_megapixels: number;
  anima_ref_cache_max: number;
  anima_style_ref_strength: number;
  anima_style_ref_fidelity: number;
  anima_style_ref_megapixels: number;
  moss_hrf_activate: boolean;
  anima_hrf_activate: boolean;
  hrf_activate: boolean;
  hrf_size: number;
  hrf_restore_size: boolean;
  anima_fd_activate: boolean;
  anima_hd_activate: boolean;
  anima_ed_activate: boolean;
  fd_activate: boolean;
  hd_activate: boolean;
  ed_activate: boolean;
  single_char_mask_enabled: boolean;
  save_to_backup: boolean;
};

type ModelPresetSummary = {
  id: string;
  name: string;
  scope: string;
  family: "moss" | "anima";
  workflow_type: string;
  supported: boolean;
  uses_sdxl: boolean;
};

function toModelPresetSummary(preset: IllustrationData): ModelPresetSummary {
  const workflowType = String(preset?.config?.illustration_workflow_type || "v3_anima").trim().toLowerCase();
  const localProfile = workflowType === "v3_anima" || workflowType === "v3";
  const family = illustrationPresetFamily(preset);
  return {
    id: String(preset?.id || ""),
    name: String(preset?.name || ""),
    scope: String(preset?.scope || "local"),
    family,
    workflow_type: workflowType,
    supported: localProfile && (family === "moss" || family === "anima"),
    uses_sdxl: workflowType === "v3" && family === "anima",
  };
}

type TestCharacter = {
  caption: string;
  x: number;
  y: number;
};

type TestConvertResult = {
  success: boolean;
  model_family: "moss" | "anima";
  model_preset_name: string;
  output_mode?: "general" | "manga";
  convert_mode?: NaiConvertMode;
  llm_convert_enabled?: boolean;
  requested_size: [number, number];
  generated_size: [number, number];
  restored_to_requested_size?: boolean;
  seed: number;
  elapsed_llm: number;
  nai_input: IllustrationData;
  converted_prompt: IllustrationData;
  assembled_summary: IllustrationData;
  preview_layout: IllustrationData | null;
};

type HistoryEntry = {
  id: string;
  created_at: string;
  status: "completed" | "success" | "failed" | "error";
  error?: string;
  model_preset_name?: string;
  model_family?: "moss" | "anima";
  family?: "moss" | "anima";
  output_mode?: "general" | "manga";
  convert_mode?: NaiConvertMode;
  llm_convert_enabled?: boolean;
  workflow_type?: string;
  requested_size?: [number, number];
  generated_size?: [number, number];
  seed?: number;
  elapsed_llm?: number;
  elapsed_gen?: number;
  elapsed_total?: number;
  backup_name?: string;
  preview_image?: string;
  nai_input?: IllustrationData;
  converted_prompt?: IllustrationData;
  assembled_summary?: IllustrationData;
  preview_layout?: IllustrationData | null;
};

const primaryPresetFields = [
  { key: "artist_preset", label: "아티스트", category: "artist_presets" },
  { key: "quality_preset", label: "품질", category: "quality_presets" },
  { key: "background_preset", label: "배경", category: "background_presets" },
  { key: "negative_preset", label: "부정", category: "negative_presets" },
] as const;

const sdxlPresetFields = [
  { key: "sdxl_artist_preset", label: "ILXL 아티스트", category: "artist_presets" },
  { key: "sdxl_quality_preset", label: "ILXL 품질", category: "quality_presets" },
  { key: "sdxl_background_preset", label: "ILXL 배경", category: "background_presets" },
  { key: "sdxl_negative_preset", label: "ILXL 부정", category: "negative_presets" },
] as const;

function snap16(value: number): number {
  const clamped = Math.max(256, Math.min(4096, Math.round(value)));
  return Math.max(256, Math.min(4096, Math.round(clamped / 16) * 16));
}

function diffPatch(current: NaiCompatSettings, saved: NaiCompatSettings): Partial<NaiCompatSettings> {
  const patch: Record<string, unknown> = {};
  for (const key of Object.keys(current) as (keyof NaiCompatSettings)[]) {
    if (current[key] !== saved[key]) {
      patch[key] = current[key];
    }
  }
  return patch as Partial<NaiCompatSettings>;
}

function llmSlotLabel(slot: string): string {
  if (!slot || slot === "none") return "미지정";
  return sharedLlmSlotLabel(slot);
}

function formatDateTime(iso: string): string {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleString("ko-KR", {
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}

function formatOutputModeLabel(family: "moss" | "anima", outputMode?: string): string {
  if (family === "moss") {
    return outputMode === "manga" ? "MOSS 만화" : "MOSS 범용";
  }
  return "ANIMA 범용";
}

function drawingPresetFields(settings: NaiCompatSettings): Partial<NaiCompatSettings> {
  const {
    enabled: _e,
    model_preset_id: _m,
    output_mode: _o,
    convert_mode: _c,
    llm_convert_enabled: _l,
    save_to_backup: _b,
    ...drawing
  } = settings;
  return drawing;
}

export function NaiCompatActivity() {
  const screen = useOptionalWorkshopScreen();
  const active = screen ? screen.active : true;
  const [wsCount, setWsCount] = useState(0);
  const [queueCount, setQueueCount] = useState(0);
  const [llmCount, setLlmCount] = useState(0);

  useEffect(() => {
    if (!active) return;
    let cancelled = false;
    const syncActiveCount = async () => {
      try {
        const data = await illustrationRequest("nai-compat/settings");
        if (!cancelled) {
          setWsCount(Math.max(0, Number(data?.active_count || 0)));
        }
      } catch {
        // Queue and LLM stream subscriptions remain active as fallbacks.
      }
    };
    void syncActiveCount();
    const unsubEvents = subscribeWorkshopEvents(
      message => {
        if (message.type === "nai_compat_activity") {
          setWsCount(Math.max(0, Number(message.data?.active_count || 0)));
        }
      },
      {
        onReconnect: () => { void syncActiveCount(); },
      },
    );
    const unsubQueue = subscribeQueueStatus(
      queue => {
        const items: IllustrationData[] = Array.isArray(queue.items) ? queue.items : [];
        setQueueCount(
          items.filter(
            item => item?.type === "nai_compat_generation" && !isFinishedQueueItem(item),
          ).length,
        );
      },
      { activateWorker: false },
    );
    const unsubLlm = subscribeLlmStreamsMonitor(state => {
      setLlmCount(state.naiCompatCount || 0);
    });
    const onVisibility = () => {
      if (!document.hidden) void syncActiveCount();
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      cancelled = true;
      unsubEvents();
      unsubQueue();
      unsubLlm();
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [active]);

  const count = Math.max(wsCount, queueCount, llmCount);
  return <IllustrationActivityFlame count={count} title={`NAI → Comfy 작업 중 · ${count}건`} />;
}

export function NaiCompatPage({ notify }: { notify: (message: string) => void }) {
  const modelSelection = useIllustrationModelSelection();
  const settingsRes = useIllustrationResource("nai-compat/settings");
  const tagsRes = useIllustrationResource("asset_mode/tags", true);
  const historyRes = useIllustrationResource("nai-compat/history", true);

  const [draft, setDraft] = useState<NaiCompatSettings | null>(null);
  const [saved, setSaved] = useState<NaiCompatSettings | null>(null);
  const [activeTool, setActiveTool] = useState<"generation" | "test" | null>(null);
  const [discardTool, setDiscardTool] = useState(false);
  const [presetEditor, setPresetEditor] = useState<{ key: string; label: string; category: string } | null>(null);
  const [editorBusy, setEditorBusy] = useState(false);
  const [presetBusy, setPresetBusy] = useState(false);
  const generationPresetsRes = useIllustrationResource(
    activeTool === "generation" ? "nai-compat/generation-presets" : null,
  );
  const [expandedHistory, setExpandedHistory] = useState<Record<string, boolean>>({});
  const [showHistoryMask, setShowHistoryMask] = useState<Record<string, boolean>>({});
  const [clearConfirm, setClearConfirm] = useState(false);
  const [clearingHistory, setClearingHistory] = useState(false);

  // Dry-run conversion tester state
  const [testPrompt, setTestPrompt] = useState(
    "masterpiece, best quality, artist:example_artist, 2girls, sunlit cafe interior, wooden table, afternoon window light, upper body",
  );
  const [testWidth, setTestWidth] = useState(1216);
  const [testHeight, setTestHeight] = useState(832);
  const [testChars, setTestChars] = useState<TestCharacter[]>([
    { caption: "girl, long silver hair, blue eyes, white blouse, smiling, holding teacup, source#talking", x: 0.3, y: 0.52 },
    { caption: "girl, short black hair, amber eyes, navy cardigan, listening attentively, target#talking", x: 0.72, y: 0.52 },
  ]);
  const [testing, setTesting] = useState(false);
  const [testError, setTestError] = useState("");
  const [testResult, setTestResult] = useState<TestConvertResult | null>(null);

  const formRef = useRef<HTMLFormElement>(null);

  useEffect(() => {
    if (!settingsRes.data) return;
    const rawLoaded = settingsRes.data.settings as NaiCompatSettings;
    const convertMode = resolveConvertMode(rawLoaded.convert_mode, rawLoaded.llm_convert_enabled);
    const loaded: NaiCompatSettings = {
      ...rawLoaded,
      output_mode: rawLoaded.output_mode === "manga" ? "manga" : "general",
      convert_mode: convertMode,
      llm_convert_enabled: convertMode === "llm",
      background_preset: String(rawLoaded.background_preset || ""),
      background_extra: String(rawLoaded.background_extra || ""),
      sdxl_background_preset: String(rawLoaded.sdxl_background_preset || ""),
      anima_ref_bbox_enabled: rawLoaded.anima_ref_bbox_enabled !== false,
    };
    setDraft(loaded);
    setSaved(loaded);
  }, [settingsRes.data]);

  useEffect(() => {
    const onCompleted = () => historyRes.reload();
    window.addEventListener("illustration-completed", onCompleted);
    const unsubEvents = subscribeWorkshopEvents(message => {
      if (message.type === "nai_compat_activity" && message.data?.history_updated) {
        historyRes.reload();
      }
    });
    return () => {
      window.removeEventListener("illustration-completed", onCompleted);
      unsubEvents();
    };
  }, [historyRes.reload]);

  const dirty = !!draft && !!saved && JSON.stringify(draft) !== JSON.stringify(saved);

  const autosave = useWorkflowAutosave({
    label: "NAI → Comfy 설정",
    value: JSON.stringify(draft),
    dirty,
    form: formRef,
    save: async () => {
      if (!draft || !saved) return;
      const patch = diffPatch(draft, saved);
      if (!Object.keys(patch).length) return;
      const result = await illustrationRequest("nai-compat/settings", patch);
      const rawNext = result.settings as NaiCompatSettings;
      const nextConvertMode = resolveConvertMode(rawNext.convert_mode, rawNext.llm_convert_enabled);
      const next: NaiCompatSettings = {
        ...rawNext,
        output_mode: rawNext.output_mode === "manga" ? "manga" : "general",
        convert_mode: nextConvertMode,
        llm_convert_enabled: nextConvertMode === "llm",
        background_preset: String(rawNext.background_preset || ""),
        background_extra: String(rawNext.background_extra || ""),
        sdxl_background_preset: String(rawNext.sdxl_background_preset || ""),
        anima_ref_bbox_enabled: rawNext.anima_ref_bbox_enabled !== false,
      };
      setSaved(next);
      setDraft(current => (current ? { ...next, ...diffPatch(current, draft) } : next));
    },
  });

  if (!draft || !settingsRes.data || !tagsRes.data) {
    return (
      <Panel title="NAI → Comfy">
        <IllustrationLoading
          error={settingsRes.error || tagsRes.error || modelSelection.resource.error || ""}
          retry={() => {
            settingsRes.reload();
            tagsRes.reload();
            modelSelection.resource.reload();
          }}
        />
      </Panel>
    );
  }

  const presetTags = tagsRes.data as Record<string, Record<string, string[]>>;
  const allModelPresets: ModelPresetSummary[] = modelSelection.presets.map(toModelPresetSummary);
  const modelPresets: ModelPresetSummary[] = allModelPresets.filter(item => item.supported);
  const activeIllustPresetId: string = String(modelSelection.data?.active_id || "");
  const activeIllustPreset = allModelPresets.find(item => item.id === activeIllustPresetId);
  const selectedPreset = draft.model_preset_id
    ? allModelPresets.find(item => item.id === draft.model_preset_id)
    : activeIllustPreset;
  const effectiveFamily: "moss" | "anima" = selectedPreset?.family || "moss";
  const isMoss = effectiveFamily === "moss";
  const usesSdxl = !!selectedPreset?.uses_sdxl;
  const mossRefAvailable = settingsRes.data.moss_reference_available !== false;
  const resolveError = !modelSelection.data
    ? ""
    : draft.model_preset_id && !selectedPreset
      ? "선택한 그림 모델 프리셋을 찾을 수 없습니다. 그림 모델을 다시 선택해야 합니다."
      : selectedPreset && !selectedPreset.supported
        ? `선택한 그림 모델(${selectedPreset.name})은 로컬 ComfyUI(MOSS/ANIMA) 워크플로우가 아닙니다. MOSS 또는 ANIMA 프리셋을 선택해야 합니다.`
        : "";
  const routing = settingsRes.data.llm_routing || { task_key: "nai_compat_convert", primary: "llm1", fallback_target: "none" };
  const historyItems: HistoryEntry[] = historyRes.data?.entries || [];
  const effectiveOutputMode: "general" | "manga" =
    isMoss && draft.output_mode === "manga" ? "manga" : "general";
  const activeConvertMode = resolveConvertMode(draft.convert_mode, draft.llm_convert_enabled);
  const activeConversionSummary = formatOutputModeLabel(effectiveFamily, effectiveOutputMode);

  function updateField<K extends keyof NaiCompatSettings>(key: K, value: NaiCompatSettings[K]) {
    setDraft(current => (current ? { ...current, [key]: value } : current));
  }

  function updateConvertMode(next: NaiConvertMode) {
    setDraft(current =>
      current ? { ...current, convert_mode: next, llm_convert_enabled: next === "llm" } : current,
    );
  }

  async function runTestConvert() {
    if (testing) return;
    setTesting(true);
    setTestError("");
    try {
      const payload = {
        input: testPrompt,
        model: "nai-diffusion-4-5-full",
        action: "generate",
        parameters: {
          width: testWidth,
          height: testHeight,
          v4_prompt: {
            caption: {
              base_caption: testPrompt,
              char_captions: testChars
                .filter(ch => ch.caption.trim())
                .map(ch => ({
                  char_caption: ch.caption.trim(),
                  centers: [{ x: Number(ch.x) || 0.5, y: Number(ch.y) || 0.5 }],
                })),
            },
            use_coords: testChars.some(ch => ch.caption.trim()),
            use_order: true,
          },
        },
      };
      const result = (await illustrationRequest("nai-compat/test-convert", {
        payload,
        settings_override: draft,
      })) as TestConvertResult;
      setTestResult(result);
    } catch (err) {
      setTestError(err instanceof Error ? err.message : "프롬프트 변환 테스트에 실패했습니다.");
    } finally {
      setTesting(false);
    }
  }

  async function handleClearHistory() {
    if (clearingHistory) return;
    setClearingHistory(true);
    try {
      await illustrationRequest("nai-compat/history/clear", {});
      setClearConfirm(false);
      historyRes.reload();
      notify("최근 변환 · 생성 기록을 비웠습니다.");
    } catch (err) {
      notify(err instanceof Error ? err.message : "기록을 비우지 못했습니다.");
    } finally {
      setClearingHistory(false);
    }
  }

  function renderPresetRow(field: { key: keyof NaiCompatSettings; label: string; category: string }) {
    const choices = presetTags[field.category] || {};
    const selected = String(draft![field.key] || "");
    const selectedTags = choices[selected];
    return (
      <div className="illust-bot-generation-preset" key={field.key}>
        <label className="field">
          {field.label} 프리셋
          <SearchableSelect
            aria-label={`${field.label} 프리셋`}
            value={selected}
            onChange={event => updateField(field.key, event.target.value as never)}
          >
            <option value="">없음</option>
            {Object.keys(choices)
              .sort((a, b) => a.localeCompare(b, "ko", { numeric: true }))
              .map(name => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            {selected && !(selected in choices) && (
              <option value={selected}>{selected} · 찾을 수 없음</option>
            )}
          </SearchableSelect>
        </label>
        <div
          className="illust-bot-generation-tags"
          role="group"
          aria-label={`${field.label} 태그`}
          tabIndex={0}
        >
          {Array.isArray(selectedTags) && selectedTags.length ? (
            selectedTags.map((tag: string, index: number) => <span key={index}>{tag}</span>)
          ) : (
            <p className="field-help">
              {selected
                ? selectedTags
                  ? "태그 없음"
                  : "프리셋을 찾을 수 없습니다."
                : "선택한 프리셋 없음"}
            </p>
          )}
        </div>
        <button
          type="button"
          className="button"
          aria-label={`${field.label} 태그 편집`}
          onClick={() => setPresetEditor({ key: field.key, label: field.label, category: field.category })}
        >
          태그 편집
        </button>
      </div>
    );
  }

  const check = (key: keyof NaiCompatSettings, label: string) => (
    <label className="illust-check">
      <input
        type="checkbox"
        checked={!!draft[key]}
        onChange={event => updateField(key, event.target.checked as never)}
      />
      {label}
    </label>
  );

  const range = (
    key: keyof NaiCompatSettings,
    label: string,
    min: number,
    max: number,
    step: number,
    unit = "",
    fallback?: number,
    ariaLabel?: string,
  ) => {
    const current = Number(draft[key] ?? fallback ?? min);
    return (
      <label className="field illust-bot-generation-range">
        <span>
          {label}
          <output>
            {current}
            {unit}
          </output>
        </span>
        <input
          type="range"
          aria-label={ariaLabel || label}
          min={min}
          max={max}
          step={step}
          value={current}
          onChange={event => updateField(key, Number(event.target.value) as never)}
        />
      </label>
    );
  };

  return (
    <div className="illust-stack illust-bot-library">
      <Panel
        title="NAI → Comfy"
        aside={
          <label className="nai-compat-toggle-row">
            <Toggle
              label="NAI → Comfy 사용"
              checked={!!draft.enabled}
              onChange={value => updateField("enabled", value)}
            />
            <span>{draft.enabled ? "사용 중" : "꺼짐"}</span>
          </label>
        }
      >
        <div className="illust-body illust-form">
          <div className="illust-preset-picker">
            <label className="field">
              사용할 그림 모델 프리셋
              <select
                value={draft.model_preset_id}
                onChange={event => updateField("model_preset_id", event.target.value)}
              >
                <option value="">
                  삽화 활성 그림 모델 따르기
                  {activeIllustPreset
                    ? ` (현재: ${activeIllustPreset.name} · ${activeIllustPreset.family.toUpperCase()})`
                    : ""}
                </option>
                {(["builtin", "local"] as const).map(scope => {
                  const items = modelPresets.filter(item => item.scope === scope);
                  return items.length ? (
                    <optgroup key={scope} label={scope === "builtin" ? "배포 프리셋" : "사용자 프리셋"}>
                      {items.map(item => (
                        <option key={item.id} value={item.id}>
                          [{item.family.toUpperCase()}] {item.name}
                        </option>
                      ))}
                    </optgroup>
                  ) : null;
                })}
              </select>
            </label>
            <label className="field">
              출력 모드
              <select
                value={effectiveOutputMode}
                disabled={!isMoss}
                onChange={event =>
                  updateField("output_mode", event.target.value as "general" | "manga")
                }
              >
                <option value="general">{isMoss ? "MOSS 범용" : "ANIMA 범용"}</option>
                <option value="manga" disabled={!isMoss}>MOSS 만화</option>
              </select>
            </label>
          </div>
          <div className="illust-actions">
            <Badge>{isMoss ? "MOSS" : usesSdxl ? "ANIMA · ILXL" : "ANIMA"}</Badge>
            <span className="field-help">
              {activeConvertMode === "llm" ? (
                <>
                  프롬프트 변환 LLM: {llmSlotLabel(routing.primary)}
                  {routing.primary_model ? ` (${routing.primary_model})` : ""}
                  {routing.fallback_target && routing.fallback_target !== "none"
                    ? ` · 폴백 ${llmSlotLabel(routing.fallback_target)}${routing.fallback_model ? ` (${routing.fallback_model})` : ""}`
                    : ""}
                </>
              ) : activeConvertMode === "mechanical" ? (
                "기계적 변환 · NAI 문법·보일러플레이트 정리 및 캐릭터 분리 (LLM 미사용)"
              ) : (
                "바로 넣기 · 입력 프롬프트 원문 그대로 전달 (LLM 미사용)"
              )}
            </span>
            {check("save_to_backup", "삽화 백업에도 저장")}
            <span className="field-help" role="status">
              {autosave.status}
            </span>
          </div>
          <p className="field-help">
            외부 요청 주소는 외부 연결(고정 주소·랜덤 주소)의 NAI → Comfy 엔드포인트를 사용하며, 클라이언트 API 키는 아무 값이나 허용합니다.
          </p>
          {isMoss && effectiveOutputMode === "manga" && activeConvertMode !== "llm" && (
            <p className="field-help">
              MOSS 만화 모드의 컷 분할과 말풍선 자동 배치는 LLM 호출 모드에서 동작합니다. 이미 작성된 만화 JSON을 넣는 경우에만 기계적 변환 또는 바로 넣기를 사용하세요.
            </p>
          )}
          {(autosave.error || autosave.inputError) && (
            <div className="notice error" role="alert">
              {autosave.error || autosave.inputError}
              {autosave.error && (
                <button type="button" className="button" onClick={() => void autosave.retry()}>
                  저장 다시 시도
                </button>
              )}
            </div>
          )}
          {resolveError && (
            <div className="notice error" role="alert">
              {resolveError}
            </div>
          )}
        </div>
      </Panel>

      <Panel title="툴박스">
        <div className="illust-body illust-bot-toolbox" aria-label="NAI → Comfy 도구">
          <button
            type="button"
            className="button"
            aria-haspopup="dialog"
            aria-expanded={activeTool === "generation"}
            onClick={() => setActiveTool("generation")}
          >
            <SlidersHorizontal size={14} />그리기 설정
          </button>
          <button
            type="button"
            className="button"
            aria-haspopup="dialog"
            aria-expanded={activeTool === "test"}
            onClick={() => setActiveTool("test")}
          >
            <FlaskConical size={14} />프롬프트 변환 테스트
          </button>
          <div
            className="nai-compat-convert-mode"
            role="radiogroup"
            aria-label="프롬프트 변환 방식"
            onKeyDown={event => {
              const index = convertModeOptions.findIndex(opt => opt.value === activeConvertMode);
              const offset = event.key === "ArrowRight" || event.key === "ArrowDown" ? 1
                : event.key === "ArrowLeft" || event.key === "ArrowUp" ? -1 : 0;
              const nextIndex = event.key === "Home" ? 0
                : event.key === "End" ? convertModeOptions.length - 1
                : offset ? (index + offset + convertModeOptions.length) % convertModeOptions.length : -1;
              if (nextIndex < 0) return;
              event.preventDefault();
              updateConvertMode(convertModeOptions[nextIndex].value);
              const buttons = event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="radio"]');
              buttons[nextIndex]?.focus();
            }}
          >
            <span className="nai-compat-convert-mode-label">변환 방식</span>
            <div className="nai-compat-convert-mode-options">
              {convertModeOptions.map(option => {
                const selected = activeConvertMode === option.value;
                return (
                  <button
                    key={option.value}
                    type="button"
                    role="radio"
                    aria-checked={selected}
                    tabIndex={selected ? 0 : -1}
                    className={selected ? "active" : undefined}
                    onClick={() => updateConvertMode(option.value)}
                  >
                    {option.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </Panel>

      <div className="illust-character-list">
        <div className="illust-character-list-heading">
          <div className="illust-character-view-controls">
            <h2>
              최근 변환 · 생성 기록 <span>{historyItems.length}건</span>
            </h2>
            <button
              type="button"
              className="button secondary small"
              onClick={() => historyRes.reload()}
            >
              <RefreshCw size={13} />새로고침
            </button>
            <button
              type="button"
              className="button danger small"
              disabled={!historyItems.length || clearingHistory}
              onClick={() => setClearConfirm(true)}
            >
              <Trash2 size={13} />기록 비우기
            </button>
          </div>
        </div>

        {historyRes.error ? (
          <div className="notice error" role="alert">
            {historyRes.error}
          </div>
        ) : !historyRes.data ? (
          <p className="field-help">기록을 불러오는 중…</p>
        ) : !historyItems.length ? (
          <Empty title="최근 변환 · 생성 기록이 없습니다">
            외부 연결(고정 주소·랜덤 주소)의 NAI → Comfy 엔드포인트로 요청이 들어오면 이곳에 기록됩니다.
          </Empty>
        ) : (
          <div className="nai-compat-history-list">
            {historyItems.map(entry => {
              const expanded = !!expandedHistory[entry.id];
              const maskVisible = showHistoryMask[entry.id] !== false;
              const imagePath = entry.backup_name
                ? `/api/backup_poster/${encodeURIComponent(entry.backup_name)}`
                : entry.preview_image
                  ? `/api/nai-compat/history/${encodeURIComponent(entry.id)}/image`
                  : "";
              const isSuccess = entry.status === "completed" || entry.status === "success";
              const entryFamily = entry.model_family || entry.family;
              const elapsedTotal =
                typeof entry.elapsed_total === "number"
                  ? entry.elapsed_total
                  : typeof entry.elapsed_gen === "number"
                    ? Number(entry.elapsed_llm || 0) + entry.elapsed_gen
                    : undefined;
              const hasImage = isSuccess && !!imagePath;
              const sizeDiffers =
                entry.requested_size &&
                entry.generated_size &&
                (entry.requested_size[0] !== entry.generated_size[0] ||
                  entry.requested_size[1] !== entry.generated_size[1]);
              return (
                <article key={entry.id} className="nai-compat-history-card">
                  <header className="nai-compat-history-head">
                    <div className="nai-compat-history-meta">
                      <Badge tone={isSuccess ? "green" : "rose"}>
                        {isSuccess ? "완료" : "실패"}
                      </Badge>
                      {entryFamily && (
                        <Badge tone="rose">
                          {entry.output_mode
                            ? formatOutputModeLabel(entryFamily, entry.output_mode)
                            : entryFamily.toUpperCase()}
                        </Badge>
                      )}
                      {entry.model_preset_name && <strong>{entry.model_preset_name}</strong>}
                      <span>{formatDateTime(entry.created_at)}</span>
                      {entry.requested_size && (
                        <span>
                          {entry.requested_size[0]}×{entry.requested_size[1]}
                          {sizeDiffers && entry.generated_size
                            ? ` → ${entry.generated_size[0]}×${entry.generated_size[1]}`
                            : ""}
                        </span>
                      )}
                      {typeof elapsedTotal === "number" && (() => {
                        const entryMode = resolveConvertMode(entry.convert_mode, entry.llm_convert_enabled);
                        return (
                          <span>
                            총 {elapsedTotal.toFixed(1)}초 (
                            {entryMode === "llm"
                              ? `LLM ${Number(entry.elapsed_llm || 0).toFixed(1)}초`
                              : formatConvertModeLabel(entryMode)}
                            )
                          </span>
                        );
                      })()}
                      {Number(entry.nai_input?.reference_count || 0) > 0 && (
                        <Badge tone="neutral">레퍼런스 {entry.nai_input?.reference_count}</Badge>
                      )}
                      {entry.nai_input?.has_i2i && <Badge tone="neutral">i2i</Badge>}
                    </div>
                    <div className="illust-actions">
                      {hasImage && entry.preview_layout && (
                        <button
                          type="button"
                          className="button secondary small"
                          onClick={() =>
                            setShowHistoryMask(current => ({ ...current, [entry.id]: !maskVisible }))
                          }
                        >
                          {maskVisible ? "BBox 숨기기" : "BBox 표시"}
                        </button>
                      )}
                      <button
                        type="button"
                        className="button secondary small"
                        onClick={() =>
                          setExpandedHistory(current => ({ ...current, [entry.id]: !expanded }))
                        }
                      >
                        {expanded ? "접기" : "자세히"}
                      </button>
                    </div>
                  </header>
                  {expanded && (
                    <div className="nai-compat-history-body">
                      <div className="nai-compat-history-box">
                        {hasImage ? (
                          <>
                            <IllustrationPreviewImage
                              path={imagePath}
                              alt={`NAI → Comfy 생성 결과 ${entry.id}`}
                              layout={entry.preview_layout}
                              showMask={maskVisible && !!entry.preview_layout}
                            />
                            {entry.preview_layout && <IllustrationMaskLegend layout={entry.preview_layout} />}
                          </>
                        ) : (
                          <div className="notice error" role="alert">
                            {entry.error || "생성된 이미지가 없습니다."}
                            {isMissingWorkflowFileError(entry.error) && <WorkflowInstallShortcut tab="삽화" />}
                          </div>
                        )}
                      </div>
                      <div className="nai-compat-history-cols">
                        <div className="nai-compat-history-box">
                          <h4>원본 NovelAI 입력</h4>
                          <pre className="nai-compat-pre">
                            {JSON.stringify(entry.nai_input, null, 2)}
                          </pre>
                        </div>
                        <div className="nai-compat-history-box">
                          <h4>변환 · 최종 조립 프롬프트</h4>
                          <pre className="nai-compat-pre">
                            {JSON.stringify(entry.assembled_summary || entry.converted_prompt, null, 2)}
                          </pre>
                        </div>
                      </div>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>

      {activeTool === "generation" && (
        <Modal
          title="NAI → Comfy · 그리기 설정"
          className="illust-character-modal"
          closeDisabled={autosave.busy || editorBusy || presetBusy}
          backgroundable={false}
          onClose={() => {
            if (dirty) setDiscardTool(true);
            else setActiveTool(null);
          }}
        >
          <div className="illust-bot-generation illust-form">
            <div className="illust-bot-generation-toolbar">
              <span className="field-help">
                현재 그림 모델: {selectedPreset?.name || (isMoss ? "MOSS" : "ANIMA")} ({isMoss ? "MOSS" : usesSdxl ? "ANIMA · ILXL" : "ANIMA"})
              </span>
              <span className="field-help" role="status">
                {autosave.status}
              </span>
            </div>
            {(autosave.error || autosave.inputError) && (
              <div className="notice error" role="alert">
                {autosave.error || autosave.inputError}
                {autosave.error && (
                  <button type="button" className="button" onClick={() => void autosave.retry()}>
                    저장 다시 시도
                  </button>
                )}
              </div>
            )}
            <DrawingSettingsPresets
              resource={generationPresetsRes}
              request={illustrationRequest}
              endpoint="nai-compat/generation-presets"
              label="NAI → Comfy · 그리기 설정"
              targetLabel="현재 NAI → Comfy 그리기 설정"
              value={drawingPresetFields(draft)}
              readOnly={false}
              busy={autosave.busy || editorBusy}
              invalid={!!autosave.inputError}
              onBusyChange={setPresetBusy}
              onApply={applied => {
                setDraft(current => (current ? { ...current, anima_ref_bbox_enabled: true, ...applied } : current));
              }}
            />
            <form ref={formRef} className="illust-form" onSubmit={event => event.preventDefault()}>
              <section className="illust-bot-generation-section" data-group="presets">
                <h3>프롬프트 프리셋</h3>
                <div className="illust-bot-generation-columns">
                  <fieldset
                    className="illust-form illust-bot-generation-family"
                    data-family={isMoss ? "moss" : "anima"}
                  >
                    <legend>{isMoss ? "MOSS" : "ANIMA"}</legend>
                    {primaryPresetFields.map(field => renderPresetRow(field))}
                  </fieldset>
                  <fieldset
                    className="illust-form illust-bot-generation-family"
                    data-family="sdxl"
                    disabled={!usesSdxl}
                  >
                    <legend>
                      ILXL{!usesSdxl && <span>현재 그림 모델에서 미사용</span>}
                    </legend>
                    {sdxlPresetFields.map(field => renderPresetRow(field))}
                  </fieldset>
                </div>
              </section>

              <fieldset className="illust-bot-generation-section illust-form" data-group="reference">
                <legend>이미지 레퍼런스</legend>
                <fieldset
                  className="illust-form illust-bot-generation-family"
                  data-family="moss"
                  disabled={!isMoss || !mossRefAvailable}
                >
                  <legend>
                    MOSS
                    {!isMoss ? (
                      <span>현재 그림 모델에서 미사용</span>
                    ) : !mossRefAvailable ? (
                      <span>사용 중지</span>
                    ) : null}
                  </legend>
                  <div className="illust-form illust-bot-generation-dependent">
                    {range("moss_ref_strength", "Strength · 레퍼런스 강도", 0, 2, 0.05, "", 1, "MOSS Strength · 레퍼런스 강도")}
                    {range("moss_ref_fidelity", "Fidelity · 디테일 유지", 0, 1, 0.05, "", 1, "MOSS Fidelity · 디테일 유지")}
                    {range(
                      "moss_ref_megapixels",
                      "레퍼런스 해상도",
                      MOSS_REF_MIN_MEGAPIXELS,
                      MOSS_REF_MAX_MEGAPIXELS,
                      0.05,
                      " MP",
                      MOSS_REF_DEFAULT_MEGAPIXELS,
                      "MOSS 레퍼런스 해상도",
                    )}
                    <label className="field">
                      레퍼런스 최대 캐시 개수
                      <input
                        aria-label="MOSS 레퍼런스 최대 캐시 개수"
                        type="number"
                        min={SNAPREF_MIN_CACHE_MAX}
                        max={SNAPREF_MAX_CACHE_MAX}
                        step={1}
                        required
                        value={draft.moss_ref_cache_max ?? SNAPREF_DEFAULT_CACHE_MAX}
                        onChange={event => {
                          if (event.target.value === "") return;
                          const parsed = Math.trunc(Number(event.target.value));
                          if (Number.isFinite(parsed)) {
                            updateField("moss_ref_cache_max", Math.max(SNAPREF_MIN_CACHE_MAX, Math.min(SNAPREF_MAX_CACHE_MAX, parsed)));
                          }
                        }}
                      />
                    </label>
                  </div>
                </fieldset>
                <fieldset
                  className="illust-form illust-bot-generation-family"
                  data-family="anima"
                  disabled={isMoss}
                >
                  <legend>
                    ANIMA{isMoss && <span>현재 그림 모델에서 미사용</span>}
                  </legend>
                  <div className="illust-form illust-bot-generation-dependent">
                    {check("anima_ref_bbox_enabled", "BBOX 레퍼런스 사용")}
                    <p className="field-help">
                      켜면 캐릭터별 BBOX 영역 마스크로 레퍼런스를 분리합니다. 끄면 1~2인 장면에서 BBOX 마스크를 해제하고 2인은 SnapRef v3 2인 모드로 분리합니다(3인 이상은 BBOX 자동 유지).
                    </p>
                    <div className="illust-bot-generation-columns">
                      <label className="field">
                        레퍼런스 전처리
                        <select
                          value={draft.anima_ref_preprocess}
                          onChange={event => updateField("anima_ref_preprocess", event.target.value)}
                        >
                          {referencePreprocessOptions.map(([optionValue, label]) => (
                            <option key={optionValue} value={optionValue}>
                              {label}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="field">
                        참조 방식
                        <select
                          value={draft.anima_ref_mode}
                          onChange={event =>
                            updateField("anima_ref_mode", event.target.value as "auto" | "char" | "cs")
                          }
                        >
                          <option value="auto">요청 타입 자동 (char / cs)</option>
                          <option value="char">캐릭터 외형 (char)</option>
                          <option value="cs">외형 + 화풍 (cs)</option>
                        </select>
                      </label>
                    </div>
                    {range("anima_ref_strength", "캐릭터 Strength", 0, 2, 0.05, "", 1, "ANIMA 캐릭터 Strength")}
                    {range("anima_ref_fidelity", "캐릭터 Fidelity", 0, 1, 0.05, "", 1, "ANIMA 캐릭터 Fidelity")}
                    {range("anima_ref_megapixels", "캐릭터 레퍼런스 해상도", 0.25, 2, 0.25, " MP", 1, "ANIMA 캐릭터 해상도")}
                    {range("anima_style_ref_strength", "스타일(Vibe) Strength", 0, 2, 0.05, "", 1, "ANIMA 스타일 Strength")}
                    {range("anima_style_ref_fidelity", "스타일(Vibe) Fidelity", 0, 1, 0.05, "", 1, "ANIMA 스타일 Fidelity")}
                    {range("anima_style_ref_megapixels", "스타일(Vibe) 해상도", 0.25, 2, 0.25, " MP", 1, "ANIMA 스타일 해상도")}
                    <label className="field">
                      레퍼런스 최대 캐시 개수
                      <input
                        aria-label="ANIMA 레퍼런스 최대 캐시 개수"
                        type="number"
                        min={SNAPREF_MIN_CACHE_MAX}
                        max={SNAPREF_MAX_CACHE_MAX}
                        step={1}
                        required
                        value={draft.anima_ref_cache_max ?? SNAPREF_DEFAULT_CACHE_MAX}
                        onChange={event => {
                          if (event.target.value === "") return;
                          const parsed = Math.trunc(Number(event.target.value));
                          if (Number.isFinite(parsed)) {
                            updateField("anima_ref_cache_max", Math.max(SNAPREF_MIN_CACHE_MAX, Math.min(SNAPREF_MAX_CACHE_MAX, parsed)));
                          }
                        }}
                      />
                    </label>
                  </div>
                </fieldset>
              </fieldset>

              <fieldset className="illust-bot-generation-section illust-form" data-group="enhancement">
                <legend>고해상도·디테일러 보정</legend>
                {range("hrf_size", "HIRESFIX 및 디테일러 적용 전 확대 배율", 1, 3, 0.05, "배", 1.5)}
                {check("hrf_restore_size", "원본 크기 복원")}
                <fieldset
                  className="illust-form illust-bot-generation-family"
                  data-family="moss"
                  disabled={!isMoss}
                >
                  <legend>
                    MOSS{!isMoss && <span>현재 그림 모델에서 미사용</span>}
                  </legend>
                  {check("moss_hrf_activate", "MOSS HIRESFIX")}
                </fieldset>
                <div className="illust-bot-generation-columns">
                  <fieldset
                    className="illust-form illust-bot-generation-family"
                    data-family="anima"
                    disabled={isMoss}
                  >
                    <legend>
                      ANIMA{isMoss && <span>현재 그림 모델에서 미사용</span>}
                    </legend>
                    {check("anima_hrf_activate", "ANIMA HIRESFIX")}
                    <div className="illust-actions">
                      {check("anima_fd_activate", "얼굴 보정 (FD)")}
                      {check("anima_hd_activate", "손 보정 (HD)")}
                      {check("anima_ed_activate", "눈 보정 (ED)")}
                    </div>
                    {check("single_char_mask_enabled", "1인 장면도 영역 마스크 적용")}
                  </fieldset>
                  <fieldset
                    className="illust-form illust-bot-generation-family"
                    data-family="sdxl"
                    disabled={!usesSdxl}
                  >
                    <legend>
                      ILXL{!usesSdxl && <span>현재 그림 모델에서 미사용</span>}
                    </legend>
                    {check("hrf_activate", "ILXL HIRESFIX")}
                    <div className="illust-actions">
                      {check("fd_activate", "얼굴 보정 (FD)")}
                      {check("hd_activate", "손 보정 (HD)")}
                      {check("ed_activate", "눈 보정 (ED)")}
                    </div>
                  </fieldset>
                </div>
              </fieldset>

              <section className="illust-bot-generation-section illust-form" data-group="image-size-seed">
                <h3>이미지 크기·시드</h3>
                <div className="illust-bot-generation-columns">
                  <label className="field">
                    해상도 결정 방식
                    <select
                      value={draft.resolution_mode}
                      onChange={event => updateField("resolution_mode", event.target.value as "request" | "fixed")}
                    >
                      <option value="request">NovelAI 요청 크기 따르기 (권장)</option>
                      <option value="fixed">고정 해상도로 생성</option>
                    </select>
                  </label>
                  <label className="field">
                    시드 결정 방식
                    <select
                      value={draft.seed_mode}
                      onChange={event => updateField("seed_mode", event.target.value as "request" | "random" | "fixed")}
                    >
                      <option value="request">요청 시드 따르기 (없으면 무작위)</option>
                      <option value="random">매번 무작위 시드</option>
                      <option value="fixed">고정 시드 사용</option>
                    </select>
                  </label>
                </div>
                {draft.resolution_mode === "request" ? (
                  <>
                    {range("internal_resolution_scale", "내부 생성 해상도 배율", 1, 3, 0.05, "배", 1)}
                    <p className="field-help">
                      {Number(draft.internal_resolution_scale ?? 1) > 1
                        ? `요청 해상도의 ${Number(draft.internal_resolution_scale)}배(16배수)로 내부 생성한 뒤 원래 요청 크기로 축소해 반환합니다. (예: 832×1216 → ${snap16(832 * Number(draft.internal_resolution_scale))}×${snap16(1216 * Number(draft.internal_resolution_scale))} → 832×1216)`
                        : "1배보다 높이면 요청 해상도보다 크게 내부 생성한 뒤 원래 요청 크기로 축소해 반환합니다."}
                    </p>
                    {check(
                      "match_exact_request_size",
                      "16배수로 생성 후 요청된 width×height와 다르면 정확한 크기로 맞춰 반환",
                    )}
                  </>
                ) : (
                  <>
                    <div className="illust-bot-generation-columns">
                      <label className="field">
                        너비 (px)
                        <input
                          type="number"
                          min={256}
                          max={4096}
                          step={16}
                          value={draft.fixed_width}
                          onChange={event => updateField("fixed_width", Number(event.target.value) || 832)}
                          onBlur={() => updateField("fixed_width", snap16(draft.fixed_width))}
                        />
                      </label>
                      <label className="field">
                        높이 (px)
                        <input
                          type="number"
                          min={256}
                          max={4096}
                          step={16}
                          value={draft.fixed_height}
                          onChange={event => updateField("fixed_height", Number(event.target.value) || 1216)}
                          onBlur={() => updateField("fixed_height", snap16(draft.fixed_height))}
                        />
                      </label>
                    </div>
                    <p className="field-help">너비·높이는 256~4096px이며, 입력을 마치면 가장 가까운 16의 배수로 맞춰집니다.</p>
                  </>
                )}
                {draft.seed_mode === "fixed" && (
                  <>
                    <fieldset className="illust-bot-generation-seed">
                      <label className="field">
                        시드
                        <input
                          type="number"
                          min={-1}
                          max={4294967295}
                          value={draft.fixed_seed}
                          onChange={event => updateField("fixed_seed", Number(event.target.value))}
                        />
                      </label>
                      <button
                        type="button"
                        className="button"
                        onClick={() => updateField("fixed_seed", Math.floor(Math.random() * 4294967295))}
                      >
                        <Dice5 size={14} />무작위 값
                      </button>
                      <button
                        type="button"
                        className="button"
                        onClick={() => updateField("fixed_seed", -1)}
                      >
                        <RotateCcw size={14} />매번 무작위
                      </button>
                    </fieldset>
                    <p className="field-help">시드가 -1이면 생성할 때마다 무작위 값을 사용합니다.</p>
                  </>
                )}
              </section>
            </form>
          </div>
        </Modal>
      )}

      {presetEditor && (
        <GenerationPresetEditor
          field={presetEditor}
          selected={String(draft[presetEditor.key as keyof NaiCompatSettings] || "")}
          readOnly={false}
          onClose={() => setPresetEditor(null)}
          onBusyChange={setEditorBusy}
          onSaved={name => {
            updateField(presetEditor.key as keyof NaiCompatSettings, name as never);
            tagsRes.reload();
            setPresetEditor(null);
          }}
        />
      )}

      {discardTool && (
        <Modal title="설정 닫기" backgroundable={false} onClose={() => setDiscardTool(false)}>
          <p>저장하지 않은 변경을 버리고 닫으시겠습니까?</p>
          <div className="modal-actions">
            <button type="button" className="button" onClick={() => setDiscardTool(false)}>
              계속 편집
            </button>
            <button
              type="button"
              className="button danger"
              onClick={() => {
                setDiscardTool(false);
                if (saved) setDraft(saved);
                setActiveTool(null);
              }}
            >
              변경 버리기
            </button>
          </div>
        </Modal>
      )}

      {activeTool === "test" && (
        <Modal
          title="NAI → Comfy · 프롬프트 변환 테스트"
          className="illust-character-modal"
          closeDisabled={testing}
          backgroundable={false}
          onClose={() => setActiveTool(null)}
        >
          <div className="illust-form">
            <p className="field-help">
              {activeConvertMode === "llm"
                ? `GPU 생성 없이 NovelAI 입력이 현재 설정(${activeConversionSummary} · ${llmSlotLabel(routing.primary)})으로 어떻게 변환되고 조립되는지 확인합니다.`
                : activeConvertMode === "mechanical"
                  ? `GPU 생성 없이 LLM을 호출하지 않고 NovelAI 문법·보일러플레이트·좌표를 기계적으로 정리해 현재 설정(${activeConversionSummary} · 기계적 변환)으로 조립된 결과를 확인합니다.`
                  : `GPU 생성 없이 입력 프롬프트 원문을 그대로 현재 설정(${activeConversionSummary} · 바로 넣기)으로 조립한 결과를 확인합니다.`}
            </p>
            <label className="field">
              NovelAI 기본 프롬프트 (base_caption / input)
              <textarea
                rows={4}
                value={testPrompt}
                onChange={event => setTestPrompt(event.target.value)}
              />
            </label>
            <div className="illust-bot-generation-columns">
              <label className="field">
                요청 너비 (px)
                <input
                  type="number"
                  min={256}
                  max={4096}
                  step={16}
                  value={testWidth}
                  onChange={event => setTestWidth(Number(event.target.value) || 832)}
                />
              </label>
              <label className="field">
                요청 높이 (px)
                <input
                  type="number"
                  min={256}
                  max={4096}
                  step={16}
                  value={testHeight}
                  onChange={event => setTestHeight(Number(event.target.value) || 1216)}
                />
              </label>
            </div>

            <div className="illust-form">
              <div className="illust-actions">
                <strong>NovelAI 인물 프롬프트 및 좌표 (char_captions)</strong>
                <button
                  type="button"
                  className="button secondary small"
                  onClick={() => setTestChars(current => [...current, { caption: "", x: 0.5, y: 0.5 }])}
                >
                  <Plus size={14} />인물 추가
                </button>
              </div>
              {testChars.map((ch, idx) => (
                <div key={idx} className="nai-compat-char-row">
                  <label className="field">
                    인물 {idx + 1} 프롬프트
                    <input
                      value={ch.caption}
                      placeholder="예: 1girl, silver hair, white dress, smiling"
                      onChange={event =>
                        setTestChars(current =>
                          current.map((item, i) => (i === idx ? { ...item, caption: event.target.value } : item)),
                        )
                      }
                    />
                  </label>
                  <label className="field">
                    중심 X
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.05}
                      value={ch.x}
                      onChange={event =>
                        setTestChars(current =>
                          current.map((item, i) => (i === idx ? { ...item, x: Number(event.target.value) } : item)),
                        )
                      }
                    />
                  </label>
                  <label className="field">
                    중심 Y
                    <input
                      type="number"
                      min={0}
                      max={1}
                      step={0.05}
                      value={ch.y}
                      onChange={event =>
                        setTestChars(current =>
                          current.map((item, i) => (i === idx ? { ...item, y: Number(event.target.value) } : item)),
                        )
                      }
                    />
                  </label>
                  <button
                    type="button"
                    className="button danger"
                    aria-label={`인물 ${idx + 1} 삭제`}
                    onClick={() => setTestChars(current => current.filter((_, i) => i !== idx))}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              ))}
            </div>

            <div className="illust-actions">
              <button
                type="button"
                className="button primary"
                disabled={testing || !testPrompt.trim()}
                onClick={() => void runTestConvert()}
              >
                <FlaskConical size={15} />
                {testing
                  ? activeConvertMode === "llm"
                    ? "LLM 변환 중…"
                    : activeConvertMode === "mechanical"
                      ? "기계적 변환 중…"
                      : "프롬프트 조립 중…"
                  : activeConvertMode === "llm"
                    ? "LLM 프롬프트 변환 테스트"
                    : activeConvertMode === "mechanical"
                      ? "기계적 변환 테스트"
                      : "바로 넣기 조립 테스트"}
              </button>
            </div>

            {testError && (
              <div className="notice error" role="alert">
                {testError}
                {isMissingWorkflowFileError(testError) && <WorkflowInstallShortcut tab="삽화" />}
              </div>
            )}

            {testResult && (
              <div className="illust-form">
                <div className="illust-actions">
                  <Badge tone="green">변환 완료</Badge>
                  <Badge tone="rose">
                    {formatOutputModeLabel(testResult.model_family, testResult.output_mode)}
                  </Badge>
                  <span className="field-help">
                    {testResult.model_preset_name} · 요청 {testResult.requested_size[0]}×{testResult.requested_size[1]} → 생성 {testResult.generated_size[0]}×{testResult.generated_size[1]}
                    {testResult.restored_to_requested_size &&
                    (testResult.requested_size[0] !== testResult.generated_size[0] ||
                      testResult.requested_size[1] !== testResult.generated_size[1])
                      ? ` → 반환 ${testResult.requested_size[0]}×${testResult.requested_size[1]}`
                      : ""}
                    {" "}·{" "}
                    {(() => {
                      const resultMode = resolveConvertMode(testResult.convert_mode, testResult.llm_convert_enabled);
                      return resultMode === "llm"
                        ? `LLM ${testResult.elapsed_llm.toFixed(2)}초`
                        : `${formatConvertModeLabel(resultMode)} (LLM 미사용)`;
                    })()}
                  </span>
                </div>
                <div className="nai-compat-preview-grid">
                  <div className="nai-compat-history-box">
                    <h4>BBox · NAI 중심점 미리보기</h4>
                    {testResult.preview_layout ? (
                      <>
                        <div
                          className="nai-compat-bbox-stage"
                          style={{
                            aspectRatio: `${testResult.generated_size[0]} / ${testResult.generated_size[1]}`,
                          }}
                        >
                          <IllustrationMaskOverlay layout={testResult.preview_layout} />
                          <svg
                            viewBox="0 0 100 100"
                            preserveAspectRatio="none"
                            style={{ position: "absolute", inset: 0, pointerEvents: "none" }}
                            aria-hidden="true"
                          >
                            {(testResult.nai_input?.characters || []).map(
                              (ch: { name?: string; center?: { x: number; y: number } }, idx: number) =>
                                ch.center ? (
                                  <g key={idx}>
                                    <circle
                                      cx={ch.center.x * 100}
                                      cy={ch.center.y * 100}
                                      r={1.8}
                                      fill="#fff"
                                      stroke="#111"
                                      strokeWidth={0.6}
                                    />
                                    <text
                                      x={ch.center.x * 100 + 2.4}
                                      y={ch.center.y * 100 + 1}
                                      fill="#fff"
                                      fontSize={3.2}
                                      fontWeight={700}
                                    >
                                      NAI#{idx + 1}
                                    </text>
                                  </g>
                                ) : null,
                            )}
                          </svg>
                        </div>
                        <IllustrationMaskLegend layout={testResult.preview_layout} />
                      </>
                    ) : (() => {
                      const mossItems = Array.isArray(testResult.assembled_summary?.moss?.items)
                        ? (testResult.assembled_summary.moss.items as IllustrationData[])
                        : [];
                      const charCount = mossItems.filter(item => item?.label === "character").length;
                      return (
                        <p className="field-help">
                          {testResult.model_family === "moss" && charCount > 0
                            ? `MOSS 어텐션 자동 라우팅 적용 (캐릭터 BBox 생략 · 인물 ${charCount}명)`
                            : "단일 장면(항목 BBox 없음)으로 변환되었습니다."}
                        </p>
                      );
                    })()}
                  </div>
                  <div className="nai-compat-history-box">
                    <h4>최종 조립 프롬프트 ({testResult.model_family.toUpperCase()})</h4>
                    <pre className="nai-compat-pre">
                      {JSON.stringify(testResult.assembled_summary, null, 2)}
                    </pre>
                  </div>
                </div>
              </div>
            )}
          </div>
        </Modal>
      )}

      {clearConfirm && (
        <Modal
          title="최근 변환 · 생성 기록 비우기"
          closeDisabled={clearingHistory}
          backgroundable={false}
          onClose={() => setClearConfirm(false)}
        >
          <div className="illust-form">
            <p>NAI → Comfy 탭에 저장된 최근 변환·생성 기록을 모두 삭제하시겠습니까? 삽화 백업에 저장된 이미지는 삭제되지 않습니다.</p>
            <div className="illust-actions">
              <button
                type="button"
                className="button"
                disabled={clearingHistory}
                onClick={() => setClearConfirm(false)}
              >
                취소
              </button>
              <button
                type="button"
                className="button danger"
                disabled={clearingHistory}
                onClick={() => void handleClearHistory()}
              >
                {clearingHistory ? "삭제 중…" : "비우기"}
              </button>
            </div>
          </div>
        </Modal>
      )}
    </div>
  );
}
