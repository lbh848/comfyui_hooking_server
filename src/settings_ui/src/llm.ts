import llmSp from "../../llm_sp.json";
export { llmSp };
export const llmRisuSlots = [
  { id: "llm_risu", label: "RisuAI 연동 LLM 1", risu_model_mode: "model" as const },
  { id: "llm_risu2", label: "RisuAI 연동 LLM 2", risu_model_mode: "submodel" as const },
];
export const LLM_DECISION_SERVICE = "systemone";
export const LLM_DECISION_DEFAULT_URL = "https://ollama.com";
export const LLM_DECISION_DEFAULT_MODEL = "clef:cloud";
export type DecisionImageFormat = "auto" | "images" | "state_image_url" | "assets";
export const LLM_DECISION_DEFAULT_IMAGE_FORMAT: DecisionImageFormat = "auto";
export const decisionImageFormats: readonly [DecisionImageFormat, string][] = [
  ["auto", "자동 감지 (권장)"],
  ["images", "Ollama 형식 (최상위 images)"],
  ["state_image_url", "OpenRouter 형식 (state 배열 image_url)"],
  ["assets", "TypeSafe 표준 (assets 맵)"],
];
export const isDecisionImageFormat = (value: unknown): value is DecisionImageFormat =>
  decisionImageFormats.some(([id]) => id === value);
export const llmDecisionSlots = [
  { id: "llm_decision", label: "판단 모델", default_model: LLM_DECISION_DEFAULT_MODEL },
] as const;
export const llmSpProfile = (id: string) => llmSp.slots.find((slot) => slot.id === id);
export const llmSpWorkflow = (id?: string) =>
  llmSp.workflows.find((wf) => wf.id === id)
  ?? llmSp.workflows.find((wf) => wf.id === llmSp.default_workflow)
  ?? llmSp.workflows[0];
export type LocalReasoningEffort = "off" | "low" | "high" | "xhigh";
export type LocalVisionDevice = "auto" | "gpu" | "cpu";
export const llmSpThinkingLabel = (mode?: string) =>
  llmSp.thinking_modes.find((item) => item.id === mode)?.label ?? llmSp.thinking_modes[0].label;
export const llmSpEffortLabel = (effort?: string) =>
  llmSp.reasoning_efforts.find((item) => item.id === effort)?.label ?? llmSp.reasoning_efforts[0].label;
export const llmSpReasoningSummary = (
  slot: Pick<LlmSlot, "local_workflow" | "local_thinking_mode" | "local_reasoning_effort">,
) =>
  llmSpWorkflow(slot.local_workflow).reasoning_control === "effort"
    ? llmSpEffortLabel(slot.local_reasoning_effort)
    : llmSpThinkingLabel(slot.local_thinking_mode);
export const llmRisuProfile = (id?: string) => llmRisuSlots.find((slot) => slot.id === id);
export const isRisuSlot = (id?: string) => Boolean(llmRisuProfile(id));
export const llmDecisionProfile = (id?: string) => llmDecisionSlots.find((slot) => slot.id === id);
export const isDecisionSlot = (id?: string) => Boolean(llmDecisionProfile(id));
export const isDecisionService = (service?: string) => service === LLM_DECISION_SERVICE;
export const risuModelModeLabel = (mode?: string) => mode === "submodel" ? "Risu 보조 모델" : "Risu 메인 모델";
export const llmSlotLabel = (id?: string) => {
  if (!id) return "LLM";
  const decision = llmDecisionProfile(id);
  if (decision) return decision.label;
  const risu = llmRisuProfile(id);
  if (risu) return risu.label;
  const sp = llmSpProfile(id);
  if (sp) return sp.label;
  if (id === "llm_sp1" || id === "llm_sp2") return llmSp.slots[0]?.label || "공방-로컬 LLM";
  if (id === "llm_risu1") return llmRisuSlots[0].label;
  return id.toUpperCase();
};

export interface LlmProvider {
  id: string;
  name: string;
  service: string;
  url: string;
  decisionImageFormat?: DecisionImageFormat;
  maxConcurrency: number;
}
export interface LlmSlot {
  id: string;
  providerId: string;
  model: string;
  alias: string;
  risu_model_mode: "model" | "submodel";
  local_workflow: string;
  local_thinking_mode: "off" | "on";
  local_reasoning_effort: LocalReasoningEffort;
  local_vision_device: LocalVisionDevice;
  stream: boolean;
  vision_compress: boolean;
  gemini_base64: boolean;
  pdf_prompt: boolean;
  pdf_prompt_format: "pdf" | "image";
  pdf_image_media_resolution: "low" | "medium" | "high";
  pdf_image_page_width: number;
  pdf_image_page_height: number;
  pdf_image_margin: number;
  pdf_image_font_size: number;
  pdf_image_line_spacing: number;
  pdf_image_font_family: string;
  pdf_image_line_break: "character" | "word";
  pdf_image_color_mode: "grayscale" | "auto";
  pdf_image_emoji: "keep" | "strip";
  pdf_image_newline: "actual" | "collapse";
  pdf_image_preserve_system_prompt: boolean;
  max_tokens: number;
  context_size: number;
  vram_headroom_mib?: number;
  stream_idle_timeout_seconds: number;
  reasoning_preset: "gemini" | "custom";
  reasoning_effort: string;
  reasoning_budget_tokens: number;
  temperature: number;
  custom_body: string;
  custom_headers: string;
}
export const llmProviders: LlmProvider[] = [
  { id: "openai", name: "OpenAI 호환 URL", service: "openai", url: "", maxConcurrency: 1 },
  { id: "gemini", name: "Gemini AI Studio", service: "gemini", url: "", maxConcurrency: 1 },
  { id: "claude", name: "Claude", service: "claude", url: "", maxConcurrency: 1 },
  { id: "vertex", name: "Vertex Gemini", service: "vertex", url: "", maxConcurrency: 1 },
  {
    id: LLM_DECISION_SERVICE,
    name: "커스텀 판단모델 URL",
    service: LLM_DECISION_SERVICE,
    url: LLM_DECISION_DEFAULT_URL,
    decisionImageFormat: LLM_DECISION_DEFAULT_IMAGE_FORMAT,
    maxConcurrency: 1,
  },
];
export const llmSlotIds = [
  ...Array.from({ length: 10 }, (_, index) => `llm${index + 1}`),
  ...llmSp.slots.map((slot) => slot.id),
  ...llmRisuSlots.map((slot) => slot.id),
  ...llmDecisionSlots.map((slot) => slot.id),
];
export const imagePdfDefaults = {
  pdf_image_media_resolution: "medium" as const,
  pdf_image_page_width: 1191,
  pdf_image_page_height: 1684,
  pdf_image_margin: 12,
  pdf_image_font_size: 16,
  pdf_image_line_spacing: 1.2,
  pdf_image_font_family: '"Malgun Gothic", "Apple SD Gothic Neo", "Noto Sans KR", "Noto Sans CJK KR", sans-serif',
  pdf_image_line_break: "character" as const,
  pdf_image_color_mode: "grayscale" as const,
  pdf_image_emoji: "keep" as const,
  pdf_image_newline: "actual" as const,
  pdf_image_preserve_system_prompt: true,
};
export const llms: LlmSlot[] = llmSlotIds.map((id) => ({
  id, providerId: llmSpProfile(id) || isRisuSlot(id) ? "" : isDecisionSlot(id) ? LLM_DECISION_SERVICE : "openai",
  model: llmSpProfile(id)
    ? llmSpWorkflow(llmSp.default_workflow).workflow_name
    : llmDecisionProfile(id)?.default_model ?? "",
  alias: llmSpProfile(id)?.alias || "",
  risu_model_mode: llmRisuProfile(id)?.risu_model_mode ?? "model",
  local_workflow: llmSp.default_workflow,
  local_thinking_mode: llmSp.default_thinking_mode as "off" | "on",
  local_reasoning_effort: llmSp.default_reasoning_effort as LocalReasoningEffort,
  local_vision_device: llmSp.default_vision_device as LocalVisionDevice,
  stream: !isDecisionSlot(id), vision_compress: isRisuSlot(id), gemini_base64: false, pdf_prompt: false,
  pdf_prompt_format: "pdf", ...imagePdfDefaults, max_tokens: llmSpProfile(id) ? 8196 : 0,
  stream_idle_timeout_seconds: llmSpProfile(id) ? 0 : isRisuSlot(id) ? 120 : 90,
  context_size: llmSp.context_size,
  ...(llmSpProfile(id) ? { vram_headroom_mib: llmSp.vram_headroom_mib } : {}),
  reasoning_preset: "custom", reasoning_effort: "", reasoning_budget_tokens: llmSpProfile(id)?.reasoning_budget_tokens || 0,
  temperature: 1, custom_body: "", custom_headers: "",
}));
export const services = [
  ["vertex", "Vertex Gemini"], ["gemini", "Gemini AI Studio"],
  ["openai", "OpenAI 호환 URL"], ["claude", "Claude"],
  [LLM_DECISION_SERVICE, "커스텀 판단모델 URL"],
];
export function serviceName(service: string) {
  return services.find(([id]) => id === service)?.[1] ?? service;
}
